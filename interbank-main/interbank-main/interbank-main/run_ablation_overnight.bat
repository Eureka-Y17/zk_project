@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================
echo 消融实验 - 一夜跑（24 次，约 8 小时）
echo 勿关机和休眠
echo ========================================
python run_ablation_expanded.py --overnight
echo.
echo 全部完成。画图请执行: cd results ^&^& python plot_ablation_figures.py
pause
