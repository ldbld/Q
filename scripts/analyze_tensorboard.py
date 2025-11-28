# -*- coding: utf-8 -*-
"""
TensorBoard训练曲线分析脚本
用于导出和分析FreqAI模型的训练损失曲线
"""

import os
import sys
import json
from pathlib import Path
from collections import defaultdict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    print("需要安装tensorboard: pip install tensorboard")
    sys.exit(1)


def extract_tensorboard_data(log_dir: str) -> dict:
    """从TensorBoard日志目录提取数据"""
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    
    data = {}
    
    # 获取所有标量标签
    scalar_tags = event_acc.Tags().get('scalars', [])
    
    for tag in scalar_tags:
        events = event_acc.Scalars(tag)
        data[tag] = {
            'steps': [e.step for e in events],
            'values': [e.value for e in events],
            'wall_times': [e.wall_time for e in events]
        }
    
    return data


def analyze_all_training_runs(model_dir: str) -> dict:
    """分析所有训练运行的数据"""
    model_path = Path(model_dir)
    
    all_runs = {}
    
    # 查找所有子训练目录
    for sub_dir in sorted(model_path.glob("sub-train-*")):
        tb_dir = sub_dir / "tensorboard"
        if tb_dir.exists():
            # 查找事件文件
            event_files = list(tb_dir.glob("events.out.tfevents.*"))
            if event_files:
                run_name = sub_dir.name
                print(f"处理: {run_name}")
                try:
                    data = extract_tensorboard_data(str(tb_dir))
                    all_runs[run_name] = data
                except Exception as e:
                    print(f"  警告: 无法读取 {run_name}: {e}")
    
    return all_runs


def print_training_summary(all_runs: dict):
    """打印训练摘要"""
    print("\n" + "="*80)
    print("训练曲线分析摘要")
    print("="*80)
    
    for run_name, data in all_runs.items():
        print(f"\n【{run_name}】")
        
        for tag, values in data.items():
            if values['values']:
                steps = values['steps']
                vals = values['values']
                
                print(f"  {tag}:")
                print(f"    - 初始值: {vals[0]:.6f}")
                print(f"    - 最终值: {vals[-1]:.6f}")
                print(f"    - 最小值: {min(vals):.6f} (step {steps[vals.index(min(vals))]})")
                print(f"    - 最大值: {max(vals):.6f}")
                print(f"    - 总步数: {len(steps)}")
                
                # 计算改进率
                if vals[0] != 0:
                    improvement = (vals[0] - vals[-1]) / vals[0] * 100
                    print(f"    - 改进率: {improvement:.2f}%")


def compare_runs(all_runs: dict):
    """对比不同训练运行的损失"""
    print("\n" + "="*80)
    print("跨训练运行对比 (检测灾难性遗忘)")
    print("="*80)
    
    # 提取所有运行的最终训练损失
    final_losses = []
    for run_name in sorted(all_runs.keys()):
        data = all_runs[run_name]
        if 'train_loss' in data:
            vals = data['train_loss']['values']
            if vals:
                final_losses.append({
                    'run': run_name,
                    'initial': vals[0],
                    'final': vals[-1],
                    'min': min(vals)
                })
    
    if final_losses:
        print("\n训练损失对比:")
        print("-" * 60)
        print(f"{'运行':<30} {'初始损失':>10} {'最终损失':>10} {'最小损失':>10}")
        print("-" * 60)
        
        for item in final_losses:
            print(f"{item['run']:<30} {item['initial']:>10.6f} {item['final']:>10.6f} {item['min']:>10.6f}")
        
        # 检测灾难性遗忘
        print("\n灾难性遗忘检测:")
        for i in range(1, len(final_losses)):
            prev = final_losses[i-1]
            curr = final_losses[i]
            
            # 如果当前运行的初始损失明显高于前一个运行的最终损失，可能存在遗忘
            if curr['initial'] > prev['final'] * 1.2:
                print(f"  ⚠️ {curr['run']}: 初始损失({curr['initial']:.6f})高于前一轮最终损失({prev['final']:.6f})的1.2倍")
            else:
                print(f"  ✓ {curr['run']}: 持续学习正常")


def export_to_csv(all_runs: dict, output_dir: str):
    """导出数据到CSV文件"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for run_name, data in all_runs.items():
        for tag, values in data.items():
            if values['values']:
                csv_file = output_path / f"{run_name}_{tag.replace('/', '_')}.csv"
                with open(csv_file, 'w') as f:
                    f.write("step,value,wall_time\n")
                    for s, v, w in zip(values['steps'], values['values'], values['wall_times']):
                        f.write(f"{s},{v},{w}\n")
                print(f"导出: {csv_file}")


def export_summary_json(all_runs: dict, output_file: str):
    """导出摘要到JSON文件"""
    summary = {}
    
    for run_name in sorted(all_runs.keys()):
        data = all_runs[run_name]
        run_summary = {}
        
        for tag, values in data.items():
            if values['values']:
                vals = values['values']
                run_summary[tag] = {
                    'initial': vals[0],
                    'final': vals[-1],
                    'min': min(vals),
                    'max': max(vals),
                    'steps': len(vals)
                }
        
        summary[run_name] = run_summary
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n摘要已导出到: {output_file}")
    return summary


if __name__ == "__main__":
    # 默认模型目录
    model_dir = "user_data/models/multiscale-v3-continual"
    
    if len(sys.argv) > 1:
        model_dir = sys.argv[1]
    
    print(f"分析模型目录: {model_dir}")
    
    # 提取所有训练数据
    all_runs = analyze_all_training_runs(model_dir)
    
    if not all_runs:
        print("未找到任何TensorBoard日志文件")
        sys.exit(1)
    
    # 打印分析摘要
    print_training_summary(all_runs)
    
    # 对比运行
    compare_runs(all_runs)
    
    # 导出数据
    output_dir = Path(model_dir) / "analysis"
    export_to_csv(all_runs, str(output_dir))
    
    summary = export_summary_json(all_runs, str(output_dir / "training_summary.json"))
    
    print("\n分析完成!")