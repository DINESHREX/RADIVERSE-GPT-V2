import collections
import unicodedata
import re
from pathlib import Path
import time
import os

DATASETS = [
    "dataset/tinystories.txt",
    "dataset/wikitext.txt",
    "dataset/openwebtext.txt"
]

def analyze_dataset(file_path):
    path = Path(file_path)
    
    stats = {
        "total_chars": 0,
        "total_lines": 0,
        "empty_lines": 0,
        "non_ascii": 0,
        "control_chars": 0,
        "urls": 0,
        "html_tags": 0,
        "tabs": 0,
        "multi_spaces": 0,
        "unusual_chars": 0
    }
    
    unusual_counter = collections.Counter()
    unusual_contexts = {}
    
    # Pre-compile regex for performance
    url_pattern = re.compile(r"https?://\S+|www\.\S+")
    html_pattern = re.compile(r"<.*?>")
    multi_space_pattern = re.compile(r" {2,}")
    # Match any character that is NOT standard ASCII printable or \n, \r, \t
    unusual_pattern = re.compile(r"[^\x20-\x7E\n\r\t]")
    
    if not path.exists():
        return None, f"File {file_path} not found."
        
    try:
        total_size = os.path.getsize(path)
    except OSError:
        total_size = 0

    start_time = time.time()
        
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["total_lines"] += 1
            stats["total_chars"] += len(line)
            
            if not line.strip():
                stats["empty_lines"] += 1
                
            stats["urls"] += len(url_pattern.findall(line))
            stats["html_tags"] += len(html_pattern.findall(line))
            stats["tabs"] += line.count('\t')
            stats["multi_spaces"] += len(multi_space_pattern.findall(line))
            
            unusual_matches = unusual_pattern.findall(line)
            if unusual_matches:
                stats["unusual_chars"] += len(unusual_matches)
                for char in unusual_matches:
                    code = ord(char)
                    
                    if code > 127:
                        stats["non_ascii"] += 1
                        
                    if unicodedata.category(char).startswith('C'):
                        stats["control_chars"] += 1
                        
                    unusual_counter[char] += 1
                    if char not in unusual_contexts:
                        idx = line.find(char)
                        start = max(0, idx - 20)
                        end = min(len(line), idx + 21)
                        context = line[start:end].replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
                        unusual_contexts[char] = context
                        
    return stats, unusual_counter, unusual_contexts

def get_char_info(char):
    code = f"U+{ord(char):04X}"
    try:
        name = unicodedata.name(char)
    except ValueError:
        name = "UNKNOWN"
    return code, name

def main():
    report_lines = []
    
    def log(msg):
        print(msg)
        report_lines.append(msg)
        
    for ds in DATASETS:
        log("=" * 60)
        log(f"DATASET: {Path(ds).name}")
        log("=" * 60)
        
        result = analyze_dataset(ds)
        
        if isinstance(result, tuple) and len(result) == 2:
            _, err = result
            log(err + "\n")
            continue
            
        stats, unusual_counter, unusual_contexts = result
        
        log(f"\nTotal Characters: {stats['total_chars']:,}")
        log(f"Total Lines: {stats['total_lines']:,}")
        log(f"Empty Lines: {stats['empty_lines']:,}")
        log("")
        log(f"URLs Found: {stats['urls']:,}")
        log(f"HTML Tags Found: {stats['html_tags']:,}")
        log(f"Tabs Found: {stats['tabs']:,}")
        log(f"Multiple Spaces Found: {stats['multi_spaces']:,}")
        log("")
        log(f"Non-ASCII Characters Found: {stats['non_ascii']:,}")
        log(f"Control Characters Found: {stats['control_chars']:,}")
        log(f"Unusual Characters Found: {stats['unusual_chars']:,}")
        log("")
        
        if unusual_counter:
            log("Top Unusual Characters:")
            log("")
            for char, count in unusual_counter.most_common(50):
                code, name = get_char_info(char)
                log(f"Character: {code} ({name})")
                log(f"Count: {count:,}")
                log(f"Example context: \"{unusual_contexts[char]}\"")
                log("")
                
        # Determine status based on presence of anomalies
        issues = (stats["urls"] > 0 or 
                 stats["html_tags"] > 0 or 
                 stats["unusual_chars"] > 0 or 
                 stats["control_chars"] > 0 or
                 stats["tabs"] > 0 or
                 stats["multi_spaces"] > 0)
                 
        log("Dataset Status:")
        if issues:
            log("⚠ Issues Found\n")
        else:
            log("✓ Clean\n")
            
    with open("audit_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"Report saved to audit_report.txt")

if __name__ == "__main__":
    main()
