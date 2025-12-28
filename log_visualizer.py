import re
import matplotlib.pyplot as plt
import argparse


def parse_log_file(log_path):
    """解析日志文件，提取epoch、loss、HR@5和NDCG@5"""
    epochs = []
    losses = []
    hr5_list = []
    ndcg5_list = []
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 匹配epoch行的正则表达式
    epoch_pattern = r'INFO:root:Epoch (\d+)\s+loss=(\d+\.\d+)\s+\[.*\]\s+dev=\(HR@5:(\d+\.\d+),NDCG@5:(\d+\.\d+)\)'
    
    for line in lines:
        match = re.match(epoch_pattern, line.strip())
        if match:
            epoch = int(match.group(1))
            loss = float(match.group(2))
            hr5 = float(match.group(3))
            ndcg5 = float(match.group(4))
            
            epochs.append(epoch)
            losses.append(loss)
            hr5_list.append(hr5)
            ndcg5_list.append(ndcg5)
    
    return epochs, losses, hr5_list, ndcg5_list


def plot_results(epochs, losses, hr5_list, ndcg5_list, log_path):
    """可视化训练结果"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 绘制损失曲线
    ax1.plot(epochs, losses, 'b-', linewidth=2)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)
    
    # 绘制HR@5和NDCG@5曲线
    ax2.plot(epochs, hr5_list, 'r-', linewidth=2, label='HR@5')
    ax2.plot(epochs, ndcg5_list, 'g-', linewidth=2, label='NDCG@5')
    ax2.set_title('Development Metrics')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 添加标题
    model_name = log_path.split('\\')[-1].split('__')[0]
    dataset = log_path.split('\\')[-1].split('__')[1]
    plt.suptitle(f'{model_name} on {dataset}', fontsize=16)
    
    plt.tight_layout()
    
    # 保存图表
    output_image = log_path.replace('.txt', '.png')
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f'图表已保存至: {output_image}')
    
    # 显示图表
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='日志可视化工具')
    parser.add_argument('--log_path', type=str, 
                        default='log\\SASRec\\SASRec__Grocery_and_Gourmet_Food__0__lr=0.001__l2=0__emb_size=64__num_layers=1__num_heads=4.txt',
                        help='日志文件路径')
    
    args = parser.parse_args()
    
    print(f'正在解析日志文件: {args.log_path}')
    epochs, losses, hr5_list, ndcg5_list = parse_log_file(args.log_path)
    
    if not epochs:
        print('未找到有效的训练记录')
        return
    
    print(f'共解析到 {len(epochs)} 个epoch记录')
    print(f'最佳HR@5: {max(hr5_list):.4f} (Epoch {epochs[hr5_list.index(max(hr5_list))]})')
    print(f'最佳NDCG@5: {max(ndcg5_list):.4f} (Epoch {epochs[ndcg5_list.index(max(ndcg5_list))]})')
    
    plot_results(epochs, losses, hr5_list, ndcg5_list, args.log_path)


if __name__ == '__main__':
    main()