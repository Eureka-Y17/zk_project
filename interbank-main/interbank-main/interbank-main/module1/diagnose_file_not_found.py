"""
诊断FileNotFoundError问题
用于帮助快速定位文件找不到的原因
"""
import os
import sys

def diagnose_file_not_found():
    print("=" * 80)
    print("FileNotFoundError 诊断工具")
    print("=" * 80)
    
    # 1. 检查datasets文件夹
    print("\n1. 检查datasets文件夹:")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    datasets_paths = [
        os.path.join(script_dir, "..", "datasets"),
        os.path.join(script_dir, "datasets"),
        "../datasets",
        "./datasets",
        "datasets"
    ]
    
    found_datasets = None
    for path in datasets_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            print(f"  ✓ 找到: {abs_path}")
            found_datasets = abs_path
            break
        else:
            print(f"  ✗ 不存在: {abs_path}")
    
    if not found_datasets:
        print("\n❌ 错误: 找不到datasets文件夹")
        print("   请确保datasets文件夹存在，或使用绝对路径指定数据路径")
        print(f"   当前脚本目录: {script_dir}")
        return
    
    # 2. 检查nodes和edges文件夹
    print("\n2. 检查子文件夹:")
    nodes_path = os.path.join(found_datasets, "nodes")
    edges_path = os.path.join(found_datasets, "edges")
    
    if os.path.exists(nodes_path):
        print(f"  ✓ nodes文件夹存在: {nodes_path}")
    else:
        print(f"  ✗ nodes文件夹不存在: {nodes_path}")
        return
    
    if os.path.exists(edges_path):
        print(f"  ✓ edges文件夹存在: {edges_path}")
    else:
        print(f"  ✗ edges文件夹不存在: {edges_path}")
        return
    
    # 3. 检查2021Q3文件（错误信息中的文件）
    print("\n3. 检查2021Q3文件（错误信息中的文件）:")
    file_correct = os.path.join(nodes_path, "2021Q3.csv")
    file_wrong = os.path.join(nodes_path, "202103.csv")
    
    if os.path.exists(file_correct):
        print(f"  ✓ 找到（正确格式）: {file_correct}")
    else:
        print(f"  ✗ 不存在（正确格式）: {file_correct}")
    
    if os.path.exists(file_wrong):
        print(f"  ⚠️  找到（错误格式）: {file_wrong}")
        print(f"     建议重命名为: 2021Q3.csv")
    else:
        print(f"  ✗ 不存在（错误格式）: {file_wrong}")
    
    # 4. 列出2021年的所有文件
    print("\n4. 2021年的文件列表:")
    if os.path.exists(nodes_path):
        files_2021 = [f for f in os.listdir(nodes_path) if "2021" in f]
        if files_2021:
            for f in sorted(files_2021):
                file_path = os.path.join(nodes_path, f)
                exists = "✓" if os.path.exists(file_path) else "✗"
                print(f"  {exists} {f}")
        else:
            print("  ✗ 没有找到2021年的文件")
    
    # 5. 检查DataPreprocessor的路径配置
    print("\n5. 检查DataPreprocessor路径配置:")
    try:
        # 添加当前目录到路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if current_dir not in sys.path:
            sys.path.insert(0, current_dir)
        
        from data_preprocessing import DataPreprocessor
        
        preprocessor = DataPreprocessor(data_path=None)
        print(f"  数据路径: {preprocessor.data_path}")
        print(f"  节点文件夹: {preprocessor.NODES_DIR}")
        
        # 测试文件名构建
        node_file, edge_file = preprocessor._quarter_to_filename(2021, 3)
        print(f"\n  2021Q3的文件名构建:")
        print(f"    节点文件: {node_file}")
        print(f"    节点文件是否存在: {os.path.exists(node_file)}")
        
        if not os.path.exists(node_file):
            print(f"\n  ❌ 问题: 构建的文件路径不存在")
            print(f"     期望格式: 2021Q3.csv")
            print(f"     请检查文件名格式是否匹配")
            
            # 检查是否有类似的文件
            if os.path.exists(nodes_path):
                similar_files = [f for f in os.listdir(nodes_path) 
                                if "2021" in f and "3" in f]
                if similar_files:
                    print(f"\n  找到类似的文件:")
                    for f in similar_files:
                        print(f"    - {f}")
        
    except ImportError as e:
        print(f"  ✗ 导入失败: {e}")
        print(f"     请确保data_preprocessing.py在同一目录下")
    except Exception as e:
        print(f"  ✗ 错误: {e}")
    
    # 6. 检查工作目录
    print("\n6. 当前工作目录:")
    print(f"  工作目录: {os.getcwd()}")
    print(f"  脚本目录: {script_dir}")
    
    # 7. 建议
    print("\n" + "=" * 80)
    print("诊断完成！")
    print("=" * 80)
    print("\n建议:")
    print("1. 如果文件名格式不匹配（如202103.csv vs 2021Q3.csv），")
    print("   需要重命名文件或修改代码支持两种格式")
    print("2. 如果路径不正确，使用绝对路径:")
    print("   preprocessor = DataPreprocessor(data_path=r'D:\\完整路径\\datasets')")
    print("3. 如果文件不存在，请确保datasets文件夹完整")

if __name__ == "__main__":
    diagnose_file_not_found()
