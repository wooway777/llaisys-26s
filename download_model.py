from modelscope import snapshot_download
# 模型下载到项目下models文件夹
model_path = snapshot_download(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    cache_dir="./models"
)
print("模型完整路径：", model_path)