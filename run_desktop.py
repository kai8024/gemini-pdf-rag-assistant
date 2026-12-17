import argparse
import multiprocessing
import os
import socket
import webbrowser
from dataclasses import replace
from getpass import getpass
from pathlib import Path
from threading import Thread

import uvicorn
from dotenv import set_key

from app import __version__
from app.core.config import Settings
from app.main import create_app


def desktop_settings() -> Settings:
    local_app_data = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    data_dir = Path(os.getenv("RAG_DATA_DIR") or local_app_data / "GeminiPDF").resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    env_file = data_dir / ".env"
    settings = Settings.from_env(env_file, default_data_dir=data_dir)

    if not settings.google_api_key:
        print("Gemini PDF necesita una clave de Google AI Studio (https://aistudio.google.com/apikey).")
        api_key = getpass("Pega tu clave API de Gemini y presiona Enter: ").strip()
        if not api_key:
            raise SystemExit("Introduce una clave API para iniciar Gemini PDF.")
        set_key(str(env_file), "GOOGLE_API_KEY", api_key)
        settings = replace(settings, google_api_key=api_key)
    return settings


class DesktopServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, *, open_browser: bool):
        super().__init__(config)
        self.open_browser = open_browser

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            url = f"http://127.0.0.1:{self.config.port}"
            print(f"Gemini PDF {__version__} disponible en {url}", flush=True)
            print("Cierra esta ventana o presiona Ctrl+C para detener la aplicación.", flush=True)
            if self.open_browser:
                Thread(target=webbrowser.open, args=(url,), daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini PDF Assistant para Windows")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--port", type=int, default=0, help="Puerto local (0 selecciona uno libre).")
    parser.add_argument("--no-browser", action="store_true", help="Iniciar sin abrir el navegador.")
    args = parser.parse_args()
    settings = desktop_settings()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        listener.listen()
        config = uvicorn.Config(
            create_app(settings),
            host="127.0.0.1",
            port=listener.getsockname()[1],
            loop="asyncio",
            http="h11",
            ws="none",
            lifespan="on",
        )
        DesktopServer(config, open_browser=not args.no_browser).run(sockets=[listener])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
