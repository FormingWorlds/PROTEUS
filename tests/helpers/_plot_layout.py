"""Layout check for the figures of validation tests."""

from __future__ import annotations


def clear_layout(fig):
    """Return ``fig`` after a check that its text is complete and covers no curve.

    Raises
    ------
    AssertionError
        If an axis label or a legend leaves the figure or meets another one, or if a legend lies
        on a line or a marker.
    """
    fig.canvas.draw()
    boxes = []
    for ax in fig.axes:
        texts = [ax.xaxis.label, ax.yaxis.label]
        boxes += [
            (text.get_text(), text.get_window_extent()) for text in texts if text.get_text()
        ]
        if ax.get_legend() is None:
            continue
        legend = ax.get_legend().get_window_extent()
        boxes.append(('legend', legend))
        for line in ax.lines:
            path = line.get_transform().transform_path(line.get_path())
            filled = line.get_linestyle() != 'None'
            hit = path.intersects_bbox(legend, filled=False) if filled else False
            hit = hit or any(legend.contains(*point) for point in path.vertices)
            assert not hit, f'the legend covers {line.get_label()}'
    for i, (name, box) in enumerate(boxes):
        inside = box.x0 >= 0 and box.y0 >= 0
        inside = inside and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
        assert inside, f'{name} leaves the figure'
        for other, second in boxes[i + 1 :]:
            assert not box.overlaps(second), f'{name} meets {other}'
    return fig
