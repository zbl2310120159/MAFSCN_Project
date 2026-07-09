"""
环境检查脚本 - 检查所有依赖库是否安装
"""

import sys


def check_package(pkg_name, import_name=None):
    """检查包是否安装"""
    if import_name is None:
        import_name = pkg_name

    try:
        __import__(import_name)
        print(f"✅ {pkg_name:20s} 已安装")
        return True
    except ImportError:
        print(f"❌ {pkg_name:20s} 未安装")
        return False


def main():
    print("=" * 50)
    print("依赖库检查")
    print("=" * 50)

    # 需要检查的库
    packages = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("sklearn", "sklearn"),
        ("jieba", "jieba"),
        ("tqdm", "tqdm"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("openpyxl", "openpyxl"),
        ("joblib", "joblib"),
        ("requests", "requests"),
    ]

    missing = []
    for pkg_name, import_name in packages:
        if not check_package(pkg_name, import_name):
            missing.append(pkg_name)

    print("\n" + "=" * 50)

    if missing:
        print(f"❌ 缺失的库: {', '.join(missing)}")
        print("\n请执行以下命令安装:")
        print(f"pip install {' '.join(missing)} -i https://pypi.tuna.tsinghua.edu.cn/simple")
    else:
        print("✅ 所有依赖库已安装完成！")

    # 显示Python版本
    print(f"\nPython版本: {sys.version}")

    # 显示torch版本和CUDA信息
    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA版本: {torch.version.cuda}")
    except:
        pass


if __name__ == "__main__":
    main()