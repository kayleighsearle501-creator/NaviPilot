# NaviPilot

NaviPilot 是一个自主船舶航线规划 / LOS 制导 / 电子海图可视化演示平台，基于 Python 和 Streamlit 构建。

## 安装步骤

1. 克隆仓库并进入项目目录。

```powershell
git clone <your-repo-url>
cd NaviPilot
```

2. 创建并激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

3. 安装依赖。

```powershell
python -m pip install -r requirements.txt
```

## 运行方法

```powershell
streamlit run app.py
```

也可以使用 Python 模块方式运行：

```powershell
python -m streamlit run app.py
```

## Windows 双击启动

Windows 用户可以双击 `run_navipilot.bat` 启动项目。脚本会自动切换到项目目录；如果项目目录下存在 `.venv` 虚拟环境，会先激活该环境，然后运行 `app.py`。

## 注意事项

- 程序运行需要 `config/ports.json`。
- 仓库提供了 `config/ports.example.json` 作为最小示例；首次运行前请复制或另存为 `config/ports.json`，并按需补充港口数据。
- 首次规划航线时可能需要联网获取地图和地理数据。
- 运行产生的缓存文件不会进入 Git 仓库。
