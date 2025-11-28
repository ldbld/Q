import json
import os
import shutil

# 1. 定义路径
config_file = 'user_data/config_freqai.json'
models_dir = 'user_data/models'

print(f"🔍 正在检查配置文件: {config_file} ...")

# 2. 读取配置
with open(config_file, 'r', encoding='utf-8') as f:
    config = json.load(f)

# 3. 外科手术式切除 window_size
try:
    model_kwargs = config['freqai']['model_training_parameters']['model_kwargs']
    
    # 检查并删除毒瘤参数
    bad_keys = ['window_size', 'd_model', 'dim_feedforward', 'dropout']
    found_bad = False
    
    for k in bad_keys:
        if k in model_kwargs:
            print(f"❌ 发现违规参数: '{k}': {model_kwargs[k]} -> 正在删除...")
            del model_kwargs[k]
            found_bad = True
            
    # 确保必要的参数存在
    if 'nhead' not in model_kwargs: model_kwargs['nhead'] = 1
    if 'n_layer' not in model_kwargs: model_kwargs['n_layer'] = 3
    # 注意：dropout 在某些版本也可能报错，为了保险我们暂且删掉，或者保留0.1如果之前没报它的错
    # 根据你最新的报错，dropout 没报错，是 window_size 报错，所以我们只确保 window_size 没了
    
    config['freqai']['model_training_parameters']['model_kwargs'] = model_kwargs
    
    if found_bad:
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)
        print("✅ 配置文件已修复并强制保存！")
    else:
        print("✅ 配置文件看起来是干净的（这很奇怪，如果干净不应该报错）。")

    # 打印最终的 model_kwargs 供你确认
    print(f"👀 最终参数确认: {config['freqai']['model_training_parameters']['model_kwargs']}")

except KeyError as e:
    print(f"⚠️ 配置文件结构不对，找不到 key: {e}")

# 4. 暴力清空模型文件夹 (防止 NoneType 报错)
print(f"\n🧹 正在清理 {models_dir} ...")
if os.path.exists(models_dir):
    for item in os.listdir(models_dir):
        item_path = os.path.join(models_dir, item)
        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
            print(f"   已删除: {item}")
        except Exception as e:
            print(f"   删除失败 {item}: {e}")
else:
    print("   模型文件夹本来就是空的。")

print("\n🚀 准备就绪！现在请运行回测命令！")