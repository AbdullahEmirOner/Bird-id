# run_dev.py
import sys, pathlib, uvicorn
sys.path.insert(0, '../src')
sys.path.append(str(pathlib.Path(__file__).resolve().parent))  # kökü path'e ekle
uvicorn.run("src.main:app", reload=True, port=8000)
