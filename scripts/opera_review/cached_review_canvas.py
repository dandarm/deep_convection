"""Cache static review-figure decorations while retaining native image artists.

The image arrays, scales, geographic transforms and foreground order are the
same as a full redraw. Coastlines, crop boxes and spines are redrawn above the
changing images. Only unchanged labels, colorbars and backgrounds are cached.
"""
from time import perf_counter
from functools import lru_cache

from cartopy.mpl.feature_artist import FeatureArtist
from matplotlib.animation import FFMpegWriter
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_agg import RendererAgg
import numpy as np


class CachedReviewWriter(FFMpegWriter):
    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi)
        self._figure = fig
        self._figure.set_dpi(self.dpi)
        self._moving = []
        for ax in fig.axes:
            if not ax.images:
                continue
            spines = set(ax.spines.values())
            artists = [artist for artist in ax.get_children()
                       if isinstance(artist, (AxesImage, FeatureArtist))
                       or (isinstance(artist, Rectangle) and artist is not ax.patch)
                       or artist in spines]
            artists.sort(key=lambda artist: artist.get_zorder())
            for artist in artists:
                artist.set_animated(True)
            self._moving.append((ax, artists))
        self._title = fig._suptitle
        self._title.set_animated(True)
        self._background = None

    def grab_frame(self, **savefig_kwargs):
        if savefig_kwargs:
            raise ValueError("Cached review writer does not accept savefig overrides")
        canvas = self._figure.canvas
        if self._background is None:
            canvas.draw()
            if canvas.get_width_height() != self.frame_size:
                raise ValueError("Cached canvas and encoder dimensions differ")
            self._background = canvas.copy_from_bbox(self._figure.bbox)
        canvas.restore_region(self._background)
        for ax, artists in self._moving:
            for artist in artists:
                ax.draw_artist(artist)
        self._figure.draw_artist(self._title)
        if self.frame_format != "rgba":
            raise ValueError("Cached review writer requires the rgba encoder input format")
        self._proc.stdin.write(canvas.buffer_rgba())


class RasterForegroundWriter(CachedReviewWriter):
    """Also retain unchanged geographic overlays in a transparent raster."""
    def grab_frame(self, **savefig_kwargs):
        if savefig_kwargs:
            raise ValueError("Cached review writer does not accept savefig overrides")
        canvas = self._figure.canvas
        if self._background is None:
            canvas.draw()
            width, height = canvas.get_width_height()
            if (width, height) != self.frame_size:
                raise ValueError("Cached canvas and encoder dimensions differ")
            self._background = canvas.copy_from_bbox(self._figure.bbox)
            foreground = RendererAgg(width, height, self.dpi)
            foreground.clear()
            for ax, artists in self._moving:
                for artist in artists:
                    if not isinstance(artist, AxesImage):
                        artist.draw(foreground)
            # draw_image expects lower-origin raster rows.
            self._foreground = np.asarray(foreground.buffer_rgba())[::-1].copy()
        canvas.restore_region(self._background)
        for ax, artists in self._moving:
            for artist in artists:
                if isinstance(artist, AxesImage):
                    ax.draw_artist(artist)
        render = canvas.get_renderer()
        gc = render.new_gc()
        try:
            render.draw_image(gc, 0, 0, self._foreground)
        finally:
            gc.restore()
        self._figure.draw_artist(self._title)
        if self.frame_format != "rgba":
            raise ValueError("Cached review writer requires rgba encoder input")
        self._proc.stdin.write(canvas.buffer_rgba())


def install(renderer):
    """Install the pixel-identical backend; leave experimental raster compositing unused."""
    if getattr(renderer, "_review_cache_installed", False):
        return
    original_mapping = renderer.indices_on_radar

    @lru_cache(maxsize=32)
    def cached_mapping(x_bytes, y_bytes, resolution):
        result = original_mapping(np.frombuffer(x_bytes, dtype=np.float64),
                                  np.frombuffer(y_bytes, dtype=np.float64), resolution)
        for array in result:
            array.setflags(write=False)
        return result

    def mapping(x, y, resolution):
        return cached_mapping(np.asarray(x, dtype=np.float64).tobytes(),
                              np.asarray(y, dtype=np.float64).tobytes(), resolution)

    def channels(ds, index):
        # Both bands share source chunks; request them together to avoid decoding twice.
        pair = ds.seviri.sel(channel=["WV_062", "IR_108"]).isel(time=index).transpose("channel", "y", "x").values
        return pair[0] - pair[1], pair[1]

    renderer.indices_on_radar = mapping
    renderer.read_channels = channels
    renderer.FFMpegWriter = CachedReviewWriter
    renderer._review_cache_installed = True
