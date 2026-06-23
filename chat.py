import torch
from tokenizers import Tokenizer

import config
from model.radiverse_gpt import RadiverseGPT


def generate(
    model,
    input_ids,
    max_new_tokens=300,
    temperature=0.8,
    top_k=50,
    repetition_penalty=1.2
):

    model.eval()

    with torch.no_grad():

        for _ in range(max_new_tokens):

            idx_cond = (
                input_ids
                if input_ids.size(1) <= config.BLOCK_SIZE
                else input_ids[:, -config.BLOCK_SIZE:]
            )

            logits = model(idx_cond)

            # If model returns (logits, loss)
            if isinstance(logits, tuple):
                logits = logits[0]

            logits = logits[:, -1, :]

            # Temperature
            logits = logits / temperature

            # Repetition penalty
            generated_tokens = input_ids[0].tolist()

            for token_id in set(generated_tokens):
                logits[0, token_id] /= repetition_penalty

            # Top-K
            v, _ = torch.topk(
                logits,
                min(top_k, logits.size(-1))
            )

            logits[logits < v[:, [-1]]] = -float("Inf")

            probs = torch.softmax(
                logits,
                dim=-1
            )

            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, idx_next),
                dim=1
            )

    return input_ids


def main():

    print("\nLoading Tokenizer...")
    tokenizer = Tokenizer.from_file(
        str(config.TOKENIZER_PATH)
    )

    print("Loading Model...")
    model = RadiverseGPT(verbose=False).to(config.DEVICE)

    checkpoint = torch.load(
        "checkpoints/best_model.pt",
        map_location=config.DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nRadiverseGPT Ready!")
    print("Type 'exit' to quit.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        input_ids = tokenizer.encode(
            user_input
        ).ids

        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=config.DEVICE
        )

        output_ids = generate(
            model=model,
            input_ids=input_tensor,
            max_new_tokens=300,
            temperature=0.8,
            top_k=50
        )

        new_tokens = output_ids[0][len(input_ids):]

        response = tokenizer.decode(
    new_tokens.tolist()
)

        print("\nRadiverseGPT:")
        print(response)
        print()


if __name__ == "__main__":
    main()