import inspect
from src.gui import APP_THEME, CUSTOM_CSS, build_gui

if __name__ == "__main__":
    app = build_gui()
    launch_kwargs = {"inbrowser": True}
    if "theme" in inspect.signature(app.launch).parameters:
        launch_kwargs["theme"] = APP_THEME
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)