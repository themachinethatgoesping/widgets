"""Backend-agnostic core for the combined viewer.

Thin registry that manages a flat list of viewer entries.  Each entry
wraps an existing viewer instance (created with ``embedded=True``) and
carries a layout hint.  Backends resolve the hints into concrete
layouts.

Cross-wiring between viewers is intentionally left to the user — call
the viewers' own ``connect_*`` or ``core.connect_*`` methods directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional


# Colormaps offered by the combined viewer's shared render controls.
SHARED_COLORMAPS: List[str] = [
    "YlGnBu_r", "viridis", "plasma", "inferno", "magma",
    "turbo", "coolwarm", "Greys", "gray", "ocean",
]


@dataclass
class ViewerEntry:
    """One viewer inside the combined window."""

    viewer: Any          # e.g. WCIViewerQt / EchogramViewerJupyter / …
    name: str
    position: str = "auto"   # layout hint ("top-left", "bottom", …)
    uid: int = 0


class CombinedViewerCore:
    """Backend-agnostic list of viewer entries.

    Usage::

        core = CombinedViewerCore()
        entry = core.add(viewer_instance, name="WCI", position="top-left")
    """

    def __init__(self) -> None:
        self._entries: List[ViewerEntry] = []
        self._next_uid: int = 1

    # ------------------------------------------------------------------
    # Add / remove
    # ------------------------------------------------------------------

    def add(
        self,
        viewer: Any,
        name: str = "",
        position: str = "auto",
    ) -> ViewerEntry:
        """Register *viewer* and return its :class:`ViewerEntry`."""
        entry = ViewerEntry(
            viewer=viewer,
            name=name or f"Viewer {self._next_uid}",
            position=position,
            uid=self._next_uid,
        )
        self._next_uid += 1
        self._entries.append(entry)
        return entry

    def remove(self, entry: ViewerEntry) -> None:
        """Unregister *entry*."""
        if entry in self._entries:
            self._entries.remove(entry)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def entries(self) -> List[ViewerEntry]:
        return list(self._entries)

    # ------------------------------------------------------------------
    # Shared render settings (drive every registered viewer at once)
    # ------------------------------------------------------------------

    def apply_render(
        self,
        *,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        colormap: Optional[str] = None,
        crosshair: Optional[bool] = None,
    ) -> None:
        """Propagate shared render settings to every registered viewer.

        Only settings a viewer actually exposes are applied (``vmin`` / ``vmax``
        / ``crosshair`` via its control panel, ``colormap`` via its core's
        ``set_colormap``), so a viewer lacking a given control is skipped. This
        is a one-way master override; each viewer keeps its own controls.
        """
        for entry in self._entries:
            core = getattr(entry.viewer, "core", entry.viewer)
            panel = getattr(core, "panel", None)
            if panel is not None:
                if vmin is not None and "vmin" in panel:
                    panel["vmin"].value = vmin
                if vmax is not None and "vmax" in panel:
                    panel["vmax"].value = vmax
                if crosshair is not None and "crosshair" in panel:
                    panel["crosshair"].value = crosshair
            if colormap is not None and hasattr(core, "set_colormap"):
                core.set_colormap(colormap)

    def render_defaults(self) -> dict:
        """Best-effort initial values for the shared render controls, taken from
        the first registered viewer that provides each setting."""
        vmin: Optional[float] = None
        vmax: Optional[float] = None
        colormap: Optional[str] = None
        crosshair: Optional[bool] = None
        for entry in self._entries:
            core = getattr(entry.viewer, "core", entry.viewer)
            panel = getattr(core, "panel", None)
            if panel is not None:
                if vmin is None and "vmin" in panel:
                    vmin = float(panel["vmin"].value)
                if vmax is None and "vmax" in panel:
                    vmax = float(panel["vmax"].value)
                if crosshair is None and "crosshair" in panel:
                    crosshair = bool(panel["crosshair"].value)
            if colormap is None:
                colormap = getattr(core, "cmap_name", None)
        return {
            "vmin": -90.0 if vmin is None else vmin,
            "vmax": -25.0 if vmax is None else vmax,
            "colormap": colormap or "YlGnBu_r",
            "crosshair": True if crosshair is None else crosshair,
        }
