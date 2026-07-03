from __future__ import annotations

import uvicorn

from app.main import create_app


def main() -> None:
    app = create_app()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
