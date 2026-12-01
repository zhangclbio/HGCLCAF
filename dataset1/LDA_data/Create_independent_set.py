import numpy as np
import os
import shutil
from sklearn.model_selection import train_test_split


class Opt:
    def __init__(self):
        # 自动获取当前脚本所在的绝对路径
        self.data_path = os.path.dirname(os.path.abspath(__file__)) + '/'


def generate_independent_test_files(opt):
    # 设置随机种子
    np.random.seed(42)

    lda_path = os.path.join(opt.data_path, 'LDA.txt')
    backup_path = os.path.join(opt.data_path, 'LDA_original.txt')

    print(f"工作目录: {opt.data_path}")

    # 1. [关键] 确保 LDA.txt 是原始完整的 (包含所有 1)
    if os.path.exists(backup_path):
        print(f"[恢复] 检测到备份文件，正在恢复原始完整数据...")
        shutil.copy(backup_path, lda_path)
        print("[成功] LDA.txt 已恢复为原始完整版本。")
    else:
        print("[备份] 首次运行，创建原始数据备份。")
        shutil.copy(lda_path, backup_path)

    # 加载完整数据用于划分
    lnc_dis_data = np.loadtxt(lda_path, dtype=np.float64)

    # 2. 获取正负样本坐标
    rows_one, cols_one = np.where(lnc_dis_data >= 1)
    all_one_index = np.column_stack((rows_one, cols_one))

    rows_zero, cols_zero = np.where(lnc_dis_data < 1)
    all_zero_index = np.column_stack((rows_zero, cols_zero))

    # 3. 划分独立测试集 (20%)
    _, in_one_index_test = train_test_split(
        all_one_index,
        test_size=0.2,
        random_state=42
    )

    # 采样负样本
    neg_indices = np.random.choice(
        len(all_zero_index),
        size=len(in_one_index_test),
        replace=False
    )
    in_zero_index_test = all_zero_index[neg_indices]

    # 4. 仅保存坐标索引，不修改 LDA.txt
    np.savetxt(os.path.join(opt.data_path, 'independent_positive.txt'), in_one_index_test, fmt='%d')
    np.savetxt(os.path.join(opt.data_path, 'independent_negative.txt'), in_zero_index_test, fmt='%d')

    print(f"[完成] 已生成索引文件。独立测试集大小: {len(in_one_index_test)}")
    print("LDA.txt 保持完整 (用于 Ground Truth 查表)。")


if __name__ == '__main__':
    opt = Opt()
    generate_independent_test_files(opt)
