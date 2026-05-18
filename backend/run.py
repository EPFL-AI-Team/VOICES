"""
Convenience launcher. Equivalent to:

    uvicorn backend.api.main:app --reload --port 8000

Run from the repo root:

    python -m backend.run
"""

import uvicorn


def main() -> None:
    uvicorn.run(
        "backend.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
