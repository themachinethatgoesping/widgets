"""Jupyter notebook combined viewer using ipywidgets layout.

Thin wrapper that hosts existing viewer instances (created with
``embedded=True``) in a shared layout with a tabbed control panel.

Usage::

    from themachinethatgoesping.widgets import (
        CombinedViewerJupyter, WCIViewerJupyter, EchogramViewerJupyter,
        MapViewerJupyter,
    )

    wci = WCIViewerJupyter(channels, embedded=True, show=False)
    echo = EchogramViewerJupyter(echogramdata, embedded=True, show=False)
    map_ = MapViewerJupyter(builder=builder, tile_builder=tb, embedded=True, show=False)

    cv = CombinedViewerJupyter()
    cv.add(wci, name="WCI")
    cv.add(echo, name="Echogram")
    cv.add(map_, name="Map")

    # manual cross-wiring
    echo.core.connect_pingviewer(wci.core)
    map_.core.connect_echogram_viewer(echo.core)
    map_.core.connect_wci_viewer(wci.core)

    cv.show()
"""
from __future__ import annotations

from typing import Any

import ipywidgets
from IPython.display import display

from .combinedviewer_core import CombinedViewerCore, ViewerEntry, SHARED_COLORMAPS


class CombinedViewerJupyter:
    """Jupyter combined viewer hosting multiple embedded viewer instances."""

    def __init__(self) -> None:
        self._core = CombinedViewerCore()
        self._graphics_widgets: list[ipywidgets.Widget] = []
        self._tab = ipywidgets.Tab()

        # -- shared render controls (drive all viewers; each keeps its own) --
        self._syncing_shared = False
        self._sh_vmin = ipywidgets.FloatSlider(
            description="vmin", min=-150, max=100, step=0.5, value=-90,
            layout=ipywidgets.Layout(width="230px"))
        self._sh_vmax = ipywidgets.FloatSlider(
            description="vmax", min=-150, max=100, step=0.5, value=-25,
            layout=ipywidgets.Layout(width="230px"))
        self._sh_cmap = ipywidgets.Dropdown(
            description="Cmap", options=SHARED_COLORMAPS, value="YlGnBu_r",
            layout=ipywidgets.Layout(width="180px"))
        self._sh_cross = ipywidgets.Checkbox(
            description="Crosshair", value=True, indent=False)
        self._sh_vmin.observe(lambda ch: self._apply_shared("vmin", ch["new"]), names="value")
        self._sh_vmax.observe(lambda ch: self._apply_shared("vmax", ch["new"]), names="value")
        self._sh_cmap.observe(lambda ch: self._apply_shared("colormap", ch["new"]), names="value")
        self._sh_cross.observe(lambda ch: self._apply_shared("crosshair", ch["new"]), names="value")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def core(self) -> CombinedViewerCore:
        return self._core

    @property
    def entries(self):
        return self._core.entries

    def add(
        self,
        viewer: Any,
        name: str = "",
        position: str = "auto",
    ) -> ViewerEntry:
        """Add an existing viewer instance (created with ``embedded=True``).

        Parameters
        ----------
        viewer
            A viewer instance with ``.graphics`` and ``.build_control_widget()``
            attributes.
        name
            Tab label for controls.
        position
            Unused for now; reserved for future grid layout control.
        """
        entry = self._core.add(viewer, name=name, position=position)

        # Store graphics widget
        self._graphics_widgets.append(viewer.graphics)

        # Add controls tab
        ctrl = viewer.build_control_widget()
        children = list(self._tab.children) + [ctrl]
        titles = [self._tab.get_title(i) for i in range(len(self._tab.children))]
        titles.append(entry.name)
        self._tab.children = children
        for i, t in enumerate(titles):
            self._tab.set_title(i, t)

        self._refresh_shared_render_defaults()

        return entry

    def _apply_shared(self, key: str, value: Any) -> None:
        """Propagate a shared render control change to all viewers."""
        if self._syncing_shared:
            return
        self._core.apply_render(**{key: value})

    def _refresh_shared_render_defaults(self) -> None:
        """Sync the shared render controls to the registered viewers' values
        (without re-propagating)."""
        d = self._core.render_defaults()
        self._syncing_shared = True
        try:
            self._sh_vmin.value = max(self._sh_vmin.min, min(self._sh_vmin.max, d["vmin"]))
            self._sh_vmax.value = max(self._sh_vmax.min, min(self._sh_vmax.max, d["vmax"]))
            if d["colormap"] not in self._sh_cmap.options:
                self._sh_cmap.options = list(self._sh_cmap.options) + [d["colormap"]]
            self._sh_cmap.value = d["colormap"]
            self._sh_cross.value = d["crosshair"]
        finally:
            self._syncing_shared = False

    def remove(self, entry: ViewerEntry) -> None:
        """Remove a viewer from the combined widget."""
        idx = next(
            (i for i, e in enumerate(self._core.entries) if e.uid == entry.uid),
            None,
        )
        if idx is not None:
            self._graphics_widgets.pop(idx)
            children = list(self._tab.children)
            children.pop(idx)
            titles = [
                self._tab.get_title(i)
                for i in range(len(self._tab.children))
                if i != idx
            ]
            self._tab.children = children
            for i, t in enumerate(titles):
                self._tab.set_title(i, t)
        self._core.remove(entry)

    def show(self) -> None:
        """Display the combined viewer widget."""
        self._refresh_shared_render_defaults()
        graphics_row = ipywidgets.HBox(self._graphics_widgets)
        shared_row = ipywidgets.HBox(
            [self._sh_vmin, self._sh_vmax, self._sh_cmap, self._sh_cross],
            layout=ipywidgets.Layout(flex_flow="row wrap"),
        )
        layout = ipywidgets.VBox([graphics_row, shared_row, self._tab])
        display(layout)
