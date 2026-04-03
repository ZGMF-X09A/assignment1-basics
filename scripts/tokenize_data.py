import pickle
import os
import pathlib
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tests.adapters import Tokenizer
import numpy as np
from tqdm import tqdm

TOKENIZER_DIR = pathlib.Path(__file__).resolve().parent.parent / "tokenizer"
VOCAB_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_vocab.pkl")
MERGES_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_merges.pkl")

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
TRAIN_TXT_DATA_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")
VAL_TXT_DATA_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-valid.txt")
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train.dat")
VAL_DATA_PATH = os.path.join(DATA_DIR, "valid.dat")

special_tokens = ["<|endoftext|>"]

# 读取词表和merges
with open(VOCAB_PATH, 'rb') as f:
    vocab = pickle.load(f)
with open(MERGES_PATH, 'rb') as f:
    merges = pickle.load(f)

# 构造tokenizer
tokenizer = Tokenizer(
    vocab=vocab,
    merges=merges,
    special_tokens=special_tokens
)

def encode_txt_as_numpy_array(tokenizer, path_to_txt, save_path, batch_lines=100):
    """
    平衡版本：
    1. 小批量合并（100行），避免单次encode过长导致O(n²)爆炸
    2. 使用临时文件避免内存累积
    3. 单次遍历，添加详细进度显示
    
    策略：100行一批是最佳平衡点
    - 太小（1行）：函数调用开销大
    - 太大（20000行）：单次BPE算法O(n²)会卡死
    """
    import tempfile
    import gc
    
    print(f"Processing {path_to_txt}...")
    print(f"Using balanced batch encoding (batch_lines={batch_lines})")
    
    # 临时文件存储tokens
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.tmp')
    temp_path = temp_file.name
    temp_file.close()
    
    dtype = np.int32
    total_tokens = 0
    line_count = 0
    last_print_time = 0
    
    try:
        import time
        start_time = time.time()
        
        # 单次遍历：小批量处理
        with open(path_to_txt, 'r', buffering=32*1024*1024, encoding='utf-8') as f:
            batch = []
            
            for line in f:
                batch.append(line)
                line_count += 1
                
                # 小批量处理，避免单次encode过长
                if len(batch) >= batch_lines:
                    # 合并成一个字符串（但不会太长）
                    combined = ''.join(batch)
                    tokens = tokenizer.encode(combined)
                    
                    # 立即写入临时文件
                    token_array = np.array(tokens, dtype=dtype)
                    with open(temp_path, 'ab') as tf:
                        token_array.tofile(tf)
                    
                    total_tokens += len(tokens)
                    del token_array, tokens
                    batch = []
                    
                    # 每5000行显示一次进度（避免输出过多）
                    if line_count % 5000 == 0:
                        current_time = time.time()
                        if current_time - last_print_time > 2:  # 至少2秒更新一次
                            elapsed = current_time - start_time
                            speed = line_count / elapsed if elapsed > 0 else 0
                            print(f"  {line_count:,} lines, {total_tokens:,} tokens ({speed:.0f} lines/s)")
                            last_print_time = current_time
                    
                    # 每100000行强制GC
                    if line_count % 100000 == 0:
                        gc.collect()
            
            # 处理剩余行
            if batch:
                combined = ''.join(batch)
                tokens = tokenizer.encode(combined)
                token_array = np.array(tokens, dtype=dtype)
                with open(temp_path, 'ab') as tf:
                    token_array.tofile(tf)
                total_tokens += len(tokens)
                del token_array, tokens
        
        print(f"Total: {line_count:,} lines, {total_tokens:,} tokens")
        print(f"Creating memmap...")
        
        # 从临时文件创建最终memmap
        final_mm = np.memmap(save_path, dtype=dtype, mode='w+', shape=(total_tokens,))
        
        # 分批读取并写入
        batch_size = 100_000_000
        with open(temp_path, 'rb') as tf:
            pos = 0
            while pos < total_tokens:
                size = min(batch_size, total_tokens - pos)
                chunk = np.fromfile(tf, dtype=dtype, count=size)
                final_mm[pos:pos+size] = chunk
                pos += size
        
        final_mm.flush()
        print(f"✓ Saved to {save_path}")
        
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass

def encode_txt_as_numpy_array_resumable(tokenizer, path_to_txt, save_path, batch_lines=50):
    """
    可断点续传版本 - 添加详细日志和错误处理
    降低batch_lines到50以避免单次encode过长
    """
    import tempfile
    import gc
    import time
    import sys
    import signal
    
    progress_file = save_path + '.progress'
    temp_path = save_path + '.tmp'
    log_file = save_path + '.log'
    
    def log(msg):
        """写日志到文件和屏幕"""
        timestamp = time.strftime('%H:%M:%S')
        log_msg = f"[{timestamp}] {msg}"
        print(log_msg)
        with open(log_file, 'a') as f:
            f.write(log_msg + '\n')
    
    def signal_handler(signum, frame):
        log(f"Received signal {signum}, saving progress...")
        sys.exit(0)
    
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    start_line = 0
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            start_line = int(f.read().strip())
        log(f"📍 Resuming from line {start_line:,}")
    
    log(f"Processing {path_to_txt}...")
    log(f"Batch: {batch_lines} lines (reduced for stability)")
    
    dtype = np.int32
    total_tokens = 0
    line_count = 0
    last_print_time = 0
    start_time = time.time()
    batch_count = 0
    
    try:
        if os.path.exists(temp_path):
            total_tokens = os.path.getsize(temp_path) // 4
            log(f"Found existing temp file with {total_tokens:,} tokens")
        
        with open(path_to_txt, 'r', buffering=16*1024*1024, encoding='utf-8') as f:
            batch = []
            
            if start_line > 0:
                log(f"Skipping first {start_line:,} lines...")
                for _ in range(start_line):
                    next(f)
                line_count = start_line
            
            for line in f:
                batch.append(line)
                line_count += 1
                
                if len(batch) >= batch_lines:
                    try:
                        # 记录每批处理的开始
                        batch_start = time.time()
                        combined = ''.join(batch)
                        
                        # 检查文本长度
                        text_len = len(combined)
                        if text_len > 50000:  # 如果单批文本超过50KB，警告
                            log(f"⚠️  Large batch at line {line_count}: {text_len} bytes")
                        
                        tokens = tokenizer.encode(combined)
                        batch_time = time.time() - batch_start
                        
                        # 如果单批耗时过长，警告
                        if batch_time > 5.0:
                            log(f"⚠️  Slow encoding at line {line_count}: {batch_time:.1f}s for {text_len} bytes")
                        
                        token_array = np.array(tokens, dtype=dtype)
                        with open(temp_path, 'ab') as tf:
                            token_array.tofile(tf)
                        
                        total_tokens += len(tokens)
                        batch_count += 1
                        del token_array, tokens, combined
                        batch = []
                        
                        # 频繁保存进度
                        with open(progress_file, 'w') as pf:
                            pf.write(str(line_count))
                        
                        if line_count % 5000 == 0:
                            current_time = time.time()
                            if current_time - last_print_time > 2:
                                elapsed = current_time - start_time
                                speed = (line_count - start_line) / elapsed if elapsed > 0 else 0
                                avg_batch_time = elapsed / batch_count if batch_count > 0 else 0
                                log(f"  {line_count:,} lines, {total_tokens:,} tokens ({speed:.0f} lines/s, {avg_batch_time:.3f}s/batch)")
                                last_print_time = current_time
                        
                        if line_count % 50000 == 0:
                            gc.collect()
                            log(f"  Checkpoint: {line_count:,} lines processed")
                            
                    except Exception as e:
                        log(f"❌ Error at line {line_count}: {e}")
                        log(f"   Batch size: {len(batch)} lines, text length: {len(combined) if 'combined' in locals() else 'N/A'}")
                        raise
            
            if batch:
                combined = ''.join(batch)
                tokens = tokenizer.encode(combined)
                token_array = np.array(tokens, dtype=dtype)
                with open(temp_path, 'ab') as tf:
                    token_array.tofile(tf)
                total_tokens += len(tokens)
                del token_array, tokens, combined
        
        log(f"Encoding complete: {line_count:,} lines, {total_tokens:,} tokens")
        log(f"Creating memmap: {total_tokens:,} tokens...")
        final_mm = np.memmap(save_path, dtype=dtype, mode='w+', shape=(total_tokens,))
        
        log("Writing data to memmap...")
        with open(temp_path, 'rb') as tf:
            pos = 0
            while pos < total_tokens:
                size = min(100_000_000, total_tokens - pos)
                chunk = np.fromfile(tf, dtype=dtype, count=size)
                final_mm[pos:pos+size] = chunk
                pos += size
                if pos % 200_000_000 == 0:
                    log(f"  Written {pos:,}/{total_tokens:,} tokens")
        
        final_mm.flush()
        log(f"✓ Successfully saved to {save_path}")
        
        # 清理临时文件
        os.remove(temp_path)
        os.remove(progress_file)
        log("Cleanup complete")
        
    except KeyboardInterrupt:
        log(f"\n⚠️  Paused at line {line_count:,}. Run again to resume.")
        raise
    except Exception as e:
        log(f"\n❌ FATAL ERROR at line {line_count:,}: {e}")
        log(f"Check {log_file} for details")
        import traceback
        with open(log_file, 'a') as f:
            traceback.print_exc(file=f)
        raise

def main():
    import time
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-lines', type=int, default=50, 
                       help='Number of lines per batch (default: 50, lower=safer)')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Tokenization with RESUMABLE encoding")
    print(f"Batch size: {args.batch_lines} lines")
    print("Ctrl+C safe - can pause and resume anytime!")
    print("=" * 70)
    print()
    
    start = time.time()
    
    print(">>> Processing TRAINING data...")
    try:
        encode_txt_as_numpy_array_resumable(tokenizer, TRAIN_TXT_DATA_PATH, TRAIN_DATA_PATH, 
                                            batch_lines=args.batch_lines)
    except KeyboardInterrupt:
        print("\n✓ Progress saved. Run again to continue.")
        return
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    print(">>> Processing VALIDATION data...")
    try:
        encode_txt_as_numpy_array_resumable(tokenizer, VAL_TXT_DATA_PATH, VAL_DATA_PATH,
                                            batch_lines=100)
    except KeyboardInterrupt:
        print("\n✓ Progress saved. Run again to continue.")
        return
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return
    
    elapsed = time.time() - start
    print()
    print("=" * 70)
    print(f"✓ Complete! Total time: {elapsed/60:.1f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()