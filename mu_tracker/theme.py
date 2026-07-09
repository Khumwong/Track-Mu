"""ttkbootstrap theme registration."""

import ttkbootstrap as ttkb


def register_varian_theme():
    """A dark navy-blue theme approximating the Varian TrueBeam console look
    (deep blue panels, cyan/orange accents) rather than a stock ttkbootstrap
    theme."""
    colors = ttkb.style.Colors(
        primary="#2E75B6", secondary="#5C7A99", success="#4CAF50",
        info="#29B6F6", warning="#FFA726", danger="#EF5350",
        light="#E3F2FD", dark="#0D2438",
        bg="#123A5C", fg="#FFFFFF",
        selectbg="#2E75B6", selectfg="#FFFFFF",
        border="#1B4F72", inputfg="#FFFFFF", inputbg="#1B4F72",
        active="#3D8BC4",
    )
    definition = ttkb.style.ThemeDefinition(name="varian", colors=colors, themetype="dark")
    style = ttkb.Style()
    style.register_theme(definition)
    return style
