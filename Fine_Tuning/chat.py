import sys
import os
import time
from pathlib import Path
import torch
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

sys.path.append(str(Path(__file__).parent.parent))
import config
import generation_config as gen_cfg
from model.radiverse_gpt import RadiverseGPT
from tokenizers import Tokenizer

console = Console()

class RadiverseChat:
    def __init__(self):
        self.device = config.DEVICE
        self.base_dir = Path(__file__).parent.parent
        self.tokenizer_path = self.base_dir / "tokenizer" / "tokenizer.json"
        
        self.best_inst_path = self.base_dir / "Fine_Tuning" / "checkpoints" / "best_instruction_model.pt"
        self.best_base_path = self.base_dir / "checkpoints" / "best_model.pt"
        
        self.history = [] # list of dicts: {"role": "user"/"assistant", "content": text}
        self.last_stats = {
            "tokens": 0,
            "latency": 0.0,
            "tps": 0.0
        }
        
        self.load_tokenizer()
        self.load_model()
        self.display_startup_report()

    def load_tokenizer(self):
        try:
            self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
            self.user_token_id = self.tokenizer.token_to_id("<|user|>")
            self.assistant_token_id = self.tokenizer.token_to_id("<|assistant|>")
            self.end_token_id = self.tokenizer.token_to_id("<|end|>")
            
            if None in [self.user_token_id, self.assistant_token_id, self.end_token_id]:
                raise ValueError("Missing special chat tokens in vocabulary.")
        except Exception as e:
            console.print(f"[red]Tokenizer Load Failed: {e}[/red]")
            sys.exit(1)

    def load_model(self):
        config.VOCAB_SIZE = 32003
        self.model = RadiverseGPT(verbose=False).to(self.device)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        
        if self.best_inst_path.exists():
            path = self.best_inst_path
            self.model_type = "Instruction Tuned Model"
        elif self.best_base_path.exists():
            path = self.best_base_path
            self.model_type = "Base Model"
        else:
            console.print("[red]No model checkpoints found![/red]")
            sys.exit(1)
            
        self.checkpoint_path = path
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            state_dict = ckpt.get('model_state_dict', ckpt)
            
            # handle embedding resize safely
            model_state = self.model.state_dict()
            for k, v in state_dict.items():
                if k in model_state:
                    if v.shape != model_state[k].shape:
                        if len(v.shape) == 2: model_state[k][:v.shape[0], :] = v
                        elif len(v.shape) == 1: model_state[k][:v.shape[0]] = v
                    else:
                        model_state[k] = v
            self.model.load_state_dict(model_state, strict=False)
            self.model.eval()
        except Exception as e:
            console.print(f"[red]Model Load Failed: {e}[/red]")
            sys.exit(1)

    def display_startup_report(self):
        console.print("="*50)
        console.print("[bold blue]RADIVERSEGPT V2 CHAT[/bold blue]")
        console.print("="*50)
        console.print(f"Model: {self.model_type}")
        console.print(f"Device: {str(self.device).upper()}")
        console.print(f"Vocabulary Size: {config.VOCAB_SIZE}")
        console.print(f"Parameter Count: {self.param_count:,}")
        console.print(f"Checkpoint Path: {self.checkpoint_path.name}")
        console.print("Type 'exit' to quit. Type 'help' for commands.")
        console.print("="*50)

    def build_prompt(self, user_input):
        # The model was only trained on single-turn data (Instruction -> Output).
        # Multi-turn history causes it to hallucinate or continue previous stories.
        # So we clear the history and only pass the current prompt.
        self.history = [{"role": "user", "content": user_input}]
        
        full_text = f"<|user|>\n{user_input}\n\n<|assistant|>\n"
        return full_text
        
    def post_process_text(self, text):
        import re
        # Fix punctuation spacing
        text = re.sub(r'\s+([.,!?:;])', r'\1', text)
        text = re.sub(r'\s+\'\s+', r"'", text)
        text = re.sub(r'([A-Za-z])\s+\'\s+([A-Za-z])', r"\1'\2", text)
        
        # Merge known broken subwords from the whitespace tokenizer
        replacements = {
            "al gor ith m": "algorithm",
            "al gor ith ms": "algorithms",
            "navig ation": "navigation",
            "de bugging": "debugging",
            "us ers": "users",
            "lo cat ions": "locations",
            "dat ab ase": "database",
            "out put": "output",
            "in put": "input",
            "process ing": "processing",
            "cogn itive": "cognitive",
            "atmo sp her ic": "atmospheric",
            "psy ch other ap y": "psychotherapy",
            "sy n thetic": "synthetic",
            "medic ations": "medications",
            "dia bet es": "diabetes",
            "vom iting": "vomiting",
            "de press ion": "depression",
            "Rad iver se GP T V 2": "RadiverseGPT V2",
            "A I": "AI",
            "S Q L": "SQL"
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
            
        return text

    def generate(self, user_input, use_old_settings=False):
        prompt = self.build_prompt(user_input)
        input_ids = self.tokenizer.encode(prompt).ids
        
        # Truncate if too long (leave 200 for generation)
        if len(input_ids) > config.BLOCK_SIZE - 200:
            # clear oldest history until fit
            while len(self.history) > 2 and len(input_ids) > config.BLOCK_SIZE - 200:
                self.history = self.history[2:]
                prompt = self.build_prompt(self.history[-1]["content"]) # rebuild
                self.history.pop() # remove the duplicate user turn added by build_prompt
                input_ids = self.tokenizer.encode(prompt).ids

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        if use_old_settings:
            temperature = 0.8
            top_k = 50
            top_p = 0.95
            max_new_tokens = 200
            repetition_penalty = 1.15
        else:
            temperature = gen_cfg.TEMPERATURE
            top_k = gen_cfg.TOP_K
            top_p = gen_cfg.TOP_P
            max_new_tokens = gen_cfg.MAX_NEW_TOKENS
            repetition_penalty = gen_cfg.REPETITION_PENALTY
        
        start_time = time.time()
        generated_tokens = 0
        response_ids = []
        
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    idx_cond = input_tensor if input_tensor.size(1) <= config.BLOCK_SIZE else input_tensor[:, -config.BLOCK_SIZE:]
                    logits = self.model(idx_cond)
                    if isinstance(logits, tuple): logits = logits[0]
                    logits = logits[:, -1, :]
                    
                    if repetition_penalty != 1.0:
                        special_tokens = {self.user_token_id, self.assistant_token_id, self.end_token_id}
                        for token in set(input_tensor[0].tolist()):
                            if not use_old_settings and token in special_tokens:
                                continue
                            if logits[0, token] > 0: logits[0, token] /= repetition_penalty
                            else: logits[0, token] *= repetition_penalty
                            
                    logits = logits / temperature
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")
                    
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float('Inf')
                    
                    probs = torch.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                    
                    if idx_next.item() == self.end_token_id:
                        break
                        
                    input_tensor = torch.cat((input_tensor, idx_next), dim=1)
                    response_ids.append(idx_next.item())
                    generated_tokens += 1
                    
                    # Streaming decode is completely disabled to preserve spacing via batch decode.
                    
        except RuntimeError as e:
            if "out of memory" in str(e):
                console.print("\n[red]CUDA Out of Memory! Clearing cache and aborting turn.[/red]")
                torch.cuda.empty_cache()
                self.history.pop() # remove failed user prompt
                return ""
            else:
                raise e
                
        latency = time.time() - start_time
        tps = generated_tokens / latency if latency > 0 else 0
        
        self.last_stats = {
            "tokens": generated_tokens,
            "latency": latency,
            "tps": tps
        }
        
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        
        # Priority 4: Decoding Heuristic Post-Processing
        response_text = self.post_process_text(response_text)
        
        self.history.append({"role": "assistant", "content": response_text})
        if not getattr(self, "suppress_streaming", False):
            print(response_text)
        return response_text

    def print_help(self):
        console.print("\n[cyan]Available Commands:[/cyan]")
        console.print("  help   - Show this menu")
        console.print("  clear  - Clear terminal and conversation memory")
        console.print("  stats  - Show model and performance statistics")
        console.print("  exit   - Quit the chat (also 'quit')\n")

    def print_stats(self):
        gpu_mem = "N/A"
        if self.device.type == 'cuda':
            gpu_mem = f"{torch.cuda.memory_allocated() / 1e6:.1f} MB"
            
        console.print("\n[magenta]==================== STATS ====================[/magenta]")
        console.print(f"Model Name        : RadiverseGPT V2 ({self.model_type})")
        console.print(f"Parameter Count   : {self.param_count:,}")
        console.print(f"Vocabulary Size   : {config.VOCAB_SIZE}")
        console.print(f"Device            : {str(self.device).upper()}")
        console.print(f"GPU Memory Usage  : {gpu_mem}")
        console.print(f"Generation Tokens : {self.last_stats['tokens']}")
        console.print(f"Response Time     : {self.last_stats['latency']:.2f} s")
        console.print(f"Tokens/sec        : {self.last_stats['tps']:.2f}")
        console.print("[magenta]===============================================[/magenta]\n")

    def chat_loop(self):
        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (KeyboardInterrupt, EOFError):
                break
                
            if not user_input:
                continue
                
            l_in = user_input.lower()
            if l_in in ['exit', 'quit']:
                break
            elif l_in == 'help':
                self.print_help()
                continue
            elif l_in == 'stats':
                self.print_stats()
                continue
            elif l_in == 'clear':
                os.system('cls' if os.name == 'nt' else 'clear')
                self.history = []
                self.display_startup_report()
                continue
                
            console.print("\n[green]RadiverseGPT >[/green] ", end="")
            self.generate(user_input)

if __name__ == "__main__":
    chat = RadiverseChat()
    chat.chat_loop()
