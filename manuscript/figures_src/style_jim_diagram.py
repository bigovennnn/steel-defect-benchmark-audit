"""Human-drawn academic schematic style modeled on Journal of Intelligent Manufacturing (Springer).

Palette and geometry follow 2023-2026 JIM articles (Visio / Illustrator style):
Arial sans-serif + STIXSans math, crisp charcoal outlines, sharp corners, dashed grouping
frames, 3D feature cuboids, orthogonal connectors, and operator circles.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Arc,
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

FONT_SANS = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
MM = 1.0 / 25.4
W2 = 174.0  # double-column width in mm
W1 = 84.0   # single-column width in mm

PAL = dict(
    # Visio / JIM Morandi pastel fills + subdued edge tints
    blue_l="#DAE8FC", blue_m="#BDD7EE", blue_d="#8FAADC", blue_ec="#3B5B8C",
    green_l="#E2EFDA", green_m="#C5E0B4", green_d="#A9D18E", green_ec="#4D7348",
    sand_l="#FFF2CC", sand_m="#FCE4D6", sand_d="#F4B183", sand_ec="#8C5E2A",
    rose_l="#FDF2F2", rose_m="#F8CECC", rose_ec="#8C423E",
    lav_l="#EAE3F2", lav_m="#D5C8E4", lav_ec="#5F4F7A",
    # Neutrals & inks
    ink="#111111", mute="#4A4F55", edge="#222222", dash="#555555",
    grid="#D9DCE2", bg="#F7F8FA", gray_l="#EAECEF", shadow="#DCE0E6",
    white="#FFFFFF",
)

_FIG_OUT = Path(__file__).resolve().parents[1] / "figures"


def apply_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "mathtext.fontset": "stixsans",
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.7,
        "axes.edgecolor": PAL["edge"],
        "axes.labelcolor": PAL["ink"],
        "text.color": PAL["ink"],
        "savefig.dpi": 600,
        "figure.dpi": 150,
    })


def canvas(w: float, h: float):
    """Blank drawing canvas whose data units are millimetres."""
    apply_rc()
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def rect(ax, x: float, y: float, w: float, h: float, fc="#FFFFFF", ec=None,
         lw: float = 0.75, r: float = 0.0, shadow: bool = False, ls="-", z: int = 2):
    """Sharp or subtly rounded Visio block with optional crisp offset shadow."""
    ec = ec or PAL["edge"]
    if shadow:
        if r > 0:
            sh = FancyBboxPatch((x + 0.45, y - 0.45), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=PAL["shadow"], ec="none", zorder=max(1, z - 1))
        else:
            sh = Rectangle((x + 0.45, y - 0.45), w, h,
                           fc=PAL["shadow"], ec="none", zorder=max(1, z - 1))
        ax.add_patch(sh)
    if r > 0:
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    else:
        p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                      joinstyle="miter")
    ax.add_patch(p)
    return p


def dashed_group(ax, x: float, y: float, w: float, h: float, title: str = "",
                 fc="#FAFAFA", ec=None, lw: float = 0.75, title_bg="#FFFFFF",
                 title_size: float = 8.3, title_color=None, pad_x: float = 3.0, z: int = 1):
    """Dashed grouping frame with serif title interrupting the top border (JIM convention)."""
    ec = ec or PAL["dash"]
    p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=(0, (3.2, 2.0)), zorder=z)
    ax.add_patch(p)
    if title:
        ax.text(x + pad_x, y + h, f" {title} ", fontsize=title_size,
                fontweight="bold", color=title_color or PAL["ink"],
                ha="left", va="center", zorder=z + 4,
                bbox=dict(boxstyle="square,pad=0.12", fc=title_bg, ec="none"))
    return p


def cuboid_3d(ax, x: float, y: float, w: float, h: float, dx: float, dy: float,
              fc_front: str, fc_top: str, fc_side: str, ec=None, lw: float = 0.65, z: int = 3):
    """Isometric 3D feature-map cuboid (front face + top parallelogram + right side parallelogram)."""
    ec = ec or PAL["edge"]
    front = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    closed=True, fc=fc_front, ec=ec, lw=lw, joinstyle="miter", zorder=z)
    top = Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                  closed=True, fc=fc_top, ec=ec, lw=lw, joinstyle="miter", zorder=z)
    side = Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                   closed=True, fc=fc_side, ec=ec, lw=lw, joinstyle="miter", zorder=z)
    ax.add_patch(front)
    ax.add_patch(top)
    ax.add_patch(side)
    return front


def txt(ax, x: float, y: float, s: str, size: float = 8.0, color=None,
        weight: str = "normal", style: str = "normal", ha: str = "center",
        va: str = "center", z: int = 6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color or PAL["ink"],
                   fontweight=weight, fontstyle=style, ha=ha, va=va, zorder=z,
                   **{"linespacing": 1.06, **kw})


def arrow(ax, p0, p1, color=None, lw: float = 0.8, ls="-", head: float = 4.0,
          z: int = 4, conn: str = "arc3,rad=0"):
    a = FancyArrowPatch(
        p0, p1,
        arrowstyle=f"-|>,head_length={head * 0.55},head_width={head * 0.30}",
        mutation_scale=1.55, color=color or PAL["edge"], lw=lw, ls=ls,
        connectionstyle=conn, zorder=z, shrinkA=0, shrinkB=0,
        joinstyle="miter", capstyle="butt",
    )
    ax.add_patch(a)
    return a


def ortho_arrow(ax, pts: list[tuple[float, float]], color=None, lw: float = 0.8,
                ls="-", head: float = 4.0, z: int = 4):
    """Orthogonal polyline ending in a sharp arrowhead on the last segment."""
    color = color or PAL["edge"]
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=z)
    return arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, head=head, z=z)


def op_circle(ax, cx: float, cy: float, sym: str, r: float = 2.3,
              fc: str = "#FFFFFF", ec=None, lw: float = 0.8, size: float = 9.5, z: int = 6):
    """Mathematical operator circle (e.g., '+', '-', 'x')."""
    ec = ec or PAL["edge"]
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, zorder=z))
    txt(ax, cx, cy - 0.06, sym, size=size, color=ec, weight="bold", z=z + 1)


def padlock(ax, cx: float, cy: float, locked: bool = True, scale: float = 1.0, z: int = 7):
    """Crisp vector padlock badge (closed dark charcoal = frozen/COCO; open crimson = trainable)."""
    bw = 2.4 * scale
    bh = 1.85 * scale
    col = "#2C353F" if locked else "#9E3530"
    # Shackle arc
    sh_w = 1.55 * scale
    sh_h = 1.75 * scale
    if locked:
        ax.add_patch(Arc((cx, cy + bh * 0.38), sh_w, sh_h, theta1=0, theta2=180,
                         color=col, lw=0.95 * scale, zorder=z))
    else:
        ax.add_patch(Arc((cx + 0.55 * scale, cy + bh * 0.50), sh_w, sh_h, theta1=15, theta2=195,
                         color=col, lw=0.95 * scale, zorder=z))
    # Lock body
    ax.add_patch(Rectangle((cx - bw / 2, cy - bh * 0.62), bw, bh,
                           fc=col, ec="#111111", lw=0.45, zorder=z + 1))
    # Keyhole dot
    ax.add_patch(Circle((cx, cy - bh * 0.16), 0.25 * scale, fc="#FFFFFF", ec="none", zorder=z + 2))


def save(fig, name: str):
    _FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(_FIG_OUT / f"{name}.pdf")
    fig.savefig(_FIG_OUT / f"{name}.png", dpi=300)
    plt.close(fig)
