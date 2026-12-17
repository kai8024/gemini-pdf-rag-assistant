# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, copy_metadata

chromadb_data, chromadb_binaries, chromadb_imports = collect_all("chromadb")

data = [
    ("app/templates", "app/templates"),
    ("app/static", "app/static"),
]
data += chromadb_data
data += copy_metadata("chromadb", recursive=True)
data += copy_metadata("langchain-google-genai", recursive=True)

analysis = Analysis(
    ["run_desktop.py"],
    pathex=[],
    binaries=chromadb_binaries,
    datas=data,
    hiddenimports=chromadb_imports + [
        "uvicorn.logging",
        "uvicorn.loops.asyncio",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.lifespan.on",
    ],
    excludes=["pytest", "playwright"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="GeminiPDF",
    console=True,
    strip=False,
    upx=False,
)
bundle = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="GeminiPDF",
)
