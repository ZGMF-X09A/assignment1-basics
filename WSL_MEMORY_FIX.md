# 🔧 WSL内存限制解决方案

## 问题诊断

WSL2默认只能使用**50%的系统内存**，这导致处理大文件时进程被杀死。

### 检查当前WSL内存限制

在WSL中运行：
```bash
free -h
```

如果`total`内存远小于你的实际RAM，说明WSL被限制了。

## ✅ 立即解决方案（推荐）

**使用优化后的串行模式 - 无需修改WSL配置：**

```bash
# 直接运行（已默认使用最安全模式）
uv run python scripts/tokenize_data.py

# 或显式指定串行
uv run python scripts/tokenize_data.py --serial
```

**特点：**
- ✅ 内存占用<300MB（极度安全）
- ✅ 适用于任何大小的文件
- ✅ 不会触发WSL内存限制
- ⏱️ 时间：15-20分钟（2GB文件）

## 🔧 永久解决方案：增加WSL内存限制

如果你需要经常处理大文件，可以增加WSL内存：

### 方法1：创建.wslconfig文件

1. **在Windows中**（不是WSL），打开PowerShell：
```powershell
notepad $env:USERPROFILE\.wslconfig
```

2. 添加以下内容（根据你的实际RAM调整）：
```ini
[wsl2]
# 设置WSL可用的最大内存（例如16GB系统设置8GB）
memory=8GB

# 设置swap大小
swap=4GB

# 设置处理器核心数
processors=8
```

3. 保存文件后，在PowerShell中重启WSL：
```powershell
wsl --shutdown
```

4. 重新打开WSL，验证：
```bash
free -h
```

### 推荐配置参考

| 系统RAM | WSL memory | swap |
|---------|-----------|------|
| 8GB | 4GB | 2GB |
| 16GB | 8GB | 4GB |
| 32GB | 16GB | 8GB |

## 📊 性能对比

| 方案 | 设置难度 | 内存占用 | 速度 | 稳定性 |
|-----|---------|---------|------|-------|
| 串行模式 | ✅ 无需设置 | <300MB | 中等 | ⭐⭐⭐⭐⭐ |
| WSL配置+并行 | ⚠️ 需要配置 | 2-3GB | 快 | ⭐⭐⭐⭐ |

## 🎯 最佳实践

### 对于当前任务（2GB文件）

**直接使用串行模式（无需任何配置）：**

```bash
cd ~/workspace/assignment1-basics
uv run python scripts/tokenize_data.py --serial
```

等待15-20分钟即可完成，绝对不会崩溃！

### 对于未来任务

如果经常处理大文件：
1. 配置 `.wslconfig` 增加内存
2. 重启WSL
3. 然后可以安全使用并行模式

## 🆘 故障排除

### Q: 进程仍然被杀死？
A: 检查磁盘空间：
```bash
df -h
```
确保输出目录有足够空间（至少2GB）

### Q: 想要更快速度？
A: 
1. 先配置WSL内存限制
2. 使用并行模式：`--parallel`
3. 但串行模式已经很快了！

### Q: 如何监控内存使用？
A: 在另一个终端运行：
```bash
watch -n 1 free -h
```

## 💡 为什么串行模式这么稳定？

新版串行模式使用**流式写入**：
- 每处理1000万token就写入磁盘
- 内存中最多只保留1000万token（约40MB）
- 完全不受WSL内存限制影响
- 适合处理任何大小的文件

---

**TL;DR**: 直接运行 `uv run python scripts/tokenize_data.py`，它会自动选择最安全的模式！
