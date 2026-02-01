# FileNotFoundError 问题诊断

## 一、错误信息

```
FileNotFoundError: 节点文件不存在: ../datasets\nodes\202103.csv
```

**关键信息**：
- 找不到文件：`202103.csv`
- 路径：`../datasets/nodes/`
- 期望的文件名格式：`202103.csv`（2021年Q3季度）

---

## 二、问题分析

### 🔴 问题1：文件名格式不匹配

**错误文件名**：`202103.csv`（没有Q）  
**实际文件名**：`2021Q3.csv`（有Q）

**代码中的文件名构建逻辑**：
```python
# data_preprocessing.py 第116行
quarter_str = f"{year}Q{quarter}"  # 格式：2021Q3
node_file = os.path.join(self.NODES_DIR, f"{quarter_str}.csv")
```

**可能原因**：
1. **代码版本不同**：朋友使用的可能是旧版本的代码，使用了不同的文件名格式
2. **数据文件命名不一致**：数据文件可能使用了不同的命名格式
3. **代码被修改**：可能有地方修改了文件名构建逻辑

---

### 🟡 问题2：路径配置问题

**错误路径**：`../datasets\nodes\202103.csv`

**可能原因**：
1. **相对路径问题**：`../datasets` 是相对路径，取决于脚本运行的工作目录
2. **路径分隔符问题**：Windows使用反斜杠 `\`，但代码可能使用了正斜杠 `/`
3. **datasets文件夹位置不对**：datasets文件夹不在预期的相对位置

---

### 🟢 问题3：数据文件缺失

**可能原因**：
1. **datasets文件夹不存在**：朋友没有下载或复制datasets文件夹
2. **文件命名不一致**：数据文件使用了不同的命名格式
3. **文件被删除或移动**：文件可能被意外删除或移动到其他位置

---

## 三、诊断步骤

### 步骤1：检查文件是否存在

```python
import os

# 检查datasets文件夹
datasets_path = "../datasets"
if not os.path.exists(datasets_path):
    print(f"❌ datasets文件夹不存在: {datasets_path}")
else:
    print(f"✓ datasets文件夹存在: {datasets_path}")

# 检查nodes文件夹
nodes_path = os.path.join(datasets_path, "nodes")
if not os.path.exists(nodes_path):
    print(f"❌ nodes文件夹不存在: {nodes_path}")
else:
    print(f"✓ nodes文件夹存在: {nodes_path}")

# 检查2021Q3文件（正确格式）
file_correct = os.path.join(nodes_path, "2021Q3.csv")
file_wrong = os.path.join(nodes_path, "202103.csv")

if os.path.exists(file_correct):
    print(f"✓ 找到文件（正确格式）: {file_correct}")
else:
    print(f"❌ 文件不存在（正确格式）: {file_correct}")

if os.path.exists(file_wrong):
    print(f"✓ 找到文件（错误格式）: {file_wrong}")
else:
    print(f"❌ 文件不存在（错误格式）: {file_wrong}")
```

### 步骤2：检查实际的文件名格式

```python
import os

nodes_path = "../datasets/nodes"
if os.path.exists(nodes_path):
    files = os.listdir(nodes_path)
    print("nodes文件夹中的文件:")
    for f in sorted(files)[:10]:  # 显示前10个文件
        print(f"  {f}")
    
    # 检查2021年的文件
    files_2021 = [f for f in files if "2021" in f]
    print(f"\n2021年的文件:")
    for f in sorted(files_2021):
        print(f"  {f}")
```

### 步骤3：检查代码中的路径配置

```python
# 检查DataPreprocessor的路径配置
from data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(data_path=None)
print(f"数据路径: {preprocessor.data_path}")
print(f"节点文件夹: {preprocessor.NODES_DIR}")
print(f"边文件夹: {preprocessor.EDGES_DIR}")

# 测试文件名构建
node_file, edge_file = preprocessor._quarter_to_filename(2021, 3)
print(f"\n2021Q3的文件名:")
print(f"  节点文件: {node_file}")
print(f"  边文件: {edge_file}")
print(f"  节点文件是否存在: {os.path.exists(node_file)}")
```

---

## 四、解决方案

### 方案1：检查并统一文件名格式

**问题**：代码期望 `2021Q3.csv`，但错误显示 `202103.csv`

**解决**：
1. **检查实际文件名**：查看datasets/nodes文件夹中的文件命名格式
2. **统一命名**：
   - 如果文件是 `202103.csv`，需要重命名为 `2021Q3.csv`
   - 或者修改代码以支持两种格式

**批量重命名脚本**（如果需要）：
```python
import os
import re

nodes_path = "../datasets/nodes"
files = os.listdir(nodes_path)

for filename in files:
    # 匹配格式：202103.csv -> 2021Q3.csv
    match = re.match(r'(\d{4})(\d{1})\.csv$', filename)
    if match:
        year = match.group(1)
        quarter = match.group(2)
        new_filename = f"{year}Q{quarter}.csv"
        old_path = os.path.join(nodes_path, filename)
        new_path = os.path.join(nodes_path, new_filename)
        os.rename(old_path, new_path)
        print(f"重命名: {filename} -> {new_filename}")
```

### 方案2：修复路径配置

**问题**：相对路径 `../datasets` 可能不正确

**解决**：
1. **使用绝对路径**：
```python
preprocessor = DataPreprocessor(
    data_path=r"D:\path\to\datasets"  # 使用绝对路径
)
```

2. **检查工作目录**：
```python
import os
print(f"当前工作目录: {os.getcwd()}")
print(f"脚本所在目录: {os.path.dirname(os.path.abspath(__file__))}")
```

3. **使用脚本相对路径**：
```python
# 在data_preprocessing.py中
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "..", "datasets")
```

### 方案3：确保数据文件完整

**检查清单**：
- [ ] datasets文件夹存在
- [ ] datasets/nodes文件夹存在
- [ ] datasets/edges文件夹存在
- [ ] 所有季度的数据文件都存在（2016Q1到2023Q4）
- [ ] 文件名格式正确（`YYYYQX.csv`，如 `2021Q3.csv`）

**快速检查脚本**：
```python
import os

datasets_path = "../datasets"
required_quarters = []
for year in range(2016, 2024):
    for quarter in range(1, 5):
        required_quarters.append(f"{year}Q{quarter}")

missing_files = []
for quarter_str in required_quarters:
    node_file = os.path.join(datasets_path, "nodes", f"{quarter_str}.csv")
    edge_file = os.path.join(datasets_path, "edges", f"edge_{quarter_str}.csv")
    
    if not os.path.exists(node_file):
        missing_files.append(f"节点文件: {quarter_str}.csv")
    if not os.path.exists(edge_file):
        missing_files.append(f"边文件: edge_{quarter_str}.csv")

if missing_files:
    print("❌ 缺失的文件:")
    for f in missing_files:
        print(f"  {f}")
else:
    print("✓ 所有文件都存在")
```

---

## 五、常见错误原因总结

### 1. 文件名格式不匹配 ⭐⭐⭐⭐⭐
- **最常见**：代码期望 `2021Q3.csv`，但文件是 `202103.csv`
- **解决**：统一文件名格式或修改代码支持两种格式

### 2. 路径配置错误 ⭐⭐⭐⭐
- **常见**：相对路径 `../datasets` 不正确
- **解决**：使用绝对路径或修复相对路径

### 3. 数据文件缺失 ⭐⭐⭐
- **常见**：datasets文件夹不存在或文件不完整
- **解决**：确保所有数据文件都存在

### 4. 工作目录不对 ⭐⭐
- **较少见**：脚本运行的工作目录不是预期的目录
- **解决**：使用脚本所在目录作为基准

### 5. 代码版本不同 ⭐⭐
- **较少见**：使用了不同版本的代码，文件名格式不同
- **解决**：统一代码版本

---

## 六、快速诊断脚本

创建一个诊断脚本 `diagnose_file_not_found.py`：

```python
"""
诊断FileNotFoundError问题
"""
import os
import sys

def diagnose_file_not_found():
    print("=" * 80)
    print("FileNotFoundError 诊断工具")
    print("=" * 80)
    
    # 1. 检查datasets文件夹
    print("\n1. 检查datasets文件夹:")
    datasets_paths = [
        "../datasets",
        "./datasets",
        "datasets",
        os.path.join(os.path.dirname(__file__), "..", "datasets")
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
    print("\n3. 检查2021Q3文件:")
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
        sys.path.insert(0, os.path.dirname(__file__))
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
        
    except Exception as e:
        print(f"  ✗ 导入失败: {e}")

if __name__ == "__main__":
    diagnose_file_not_found()
```

---

## 七、给朋友的建议

### 立即检查：

1. **检查datasets文件夹是否存在**
   ```bash
   # 在项目根目录运行
   ls datasets/nodes/2021Q3.csv  # Linux/Mac
   dir datasets\nodes\2021Q3.csv  # Windows
   ```

2. **检查文件名格式**
   - 正确格式：`2021Q3.csv`（有Q）
   - 错误格式：`202103.csv`（没有Q）

3. **使用绝对路径**
   ```python
   preprocessor = DataPreprocessor(
       data_path=r"D:\完整路径\到\datasets"  # 使用绝对路径
   )
   ```

4. **运行诊断脚本**
   - 运行上面的 `diagnose_file_not_found.py`
   - 查看输出，确定具体问题

### 最可能的原因：

根据错误信息 `202103.csv`（没有Q），**最可能的原因是文件名格式不匹配**。

**解决方案**：
1. 检查实际文件名格式
2. 如果文件是 `202103.csv`，需要重命名为 `2021Q3.csv`
3. 或者修改代码以支持两种格式

---

## 八、总结

**FileNotFoundError的主要原因**：
1. 🔴 **文件名格式不匹配**（最常见）- `202103.csv` vs `2021Q3.csv`
2. 🟡 **路径配置错误** - 相对路径不正确
3. 🟢 **数据文件缺失** - datasets文件夹不存在或不完整

**快速解决**：
1. 检查文件名格式
2. 使用绝对路径
3. 运行诊断脚本确定问题
