"""Export the homepage sculpture as a script-free looping SVG for the README.

Run with: uv run --with playwright python scripts/render_readme_hero.py
"""
from math import cos, gcd, tau
from pathlib import Path
from xml.etree import ElementTree as ET

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
SVG = "{http://www.w3.org/2000/svg}"
POSES = 48


def smooth_curve(path: str) -> str:
    """Fit closed cubic segments to the dense polyline from the homepage."""
    points = [tuple(map(float, item[1:].split(","))) for item in path.split()]
    if points[0] != points[-1]:
        raise ValueError("Expected a closed mesh curve")
    points.pop()
    count = len(points)
    step = gcd(8 if count >= 80 else 4, count)

    def coordinate(index: int, handle: int = 0) -> str:
        # Estimate each tangent from the original neighbouring mesh samples.
        before, after = points[(index - 1) % count], points[(index + 1) % count]
        return ",".join(
            f"{value + handle * step * (end - start) / 6:.1f}"
            for value, start, end in zip(points[index % count], before, after)
        )

    parts = ["M" + coordinate(0), "C" + coordinate(0, 1)]
    for end in range(step, count + 1, step):
        if end > step:
            parts.append("S")
        parts.extend([coordinate(end, -1), coordinate(end)])
    return " ".join(parts) + "Z"


def animate(element: ET.Element, attribute: str, poses: list[str]) -> None:
    element.set(attribute, poses[0])
    ET.SubElement(element, SVG + "animate", {
        "attributeName": attribute, "dur": "14.4s", "repeatCount": "indefinite",
        "values": ";".join([*poses, poses[0]]),
    })


def main() -> None:
    ET.register_namespace("", SVG[1:-1])
    banner = ET.parse(ASSETS / "readme-hero.svg")
    with sync_playwright() as runner:
        browser = runner.chromium.launch(channel="msedge")
        page = browser.new_page()
        page.add_script_tag(path=ROOT / "web/library.js")
        page.evaluate("""() => {
            window.createSvgElement = (tag, attrs) => {
                const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
                for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
                return node;
            };
            window.mesh = makeSculpture();
        }""")
        surface = ET.fromstring(page.evaluate("new XMLSerializer().serializeToString(mesh)"))
        curves = surface.findall(f".//{SVG}g[@class='sculpture-mesh']/{SVG}path")
        frames = [[] for _ in curves]
        shadows = []
        for index in range(POSES):
            angle = tau * index / POSES
            paths, radius = page.evaluate("""([seconds, angle]) => {
                mesh.drawSurface(seconds, angle);
                return [Array.from(mesh.querySelectorAll(".sculpture-mesh path"), p => p.getAttribute("d")),
                        mesh.querySelector("ellipse").getAttribute("rx")];
            }""", [8 * (1 - cos(angle)), angle])
            for poses, path in zip(frames, paths, strict=True):
                poses.append(smooth_curve(path))
            shadows.append(radius)
        browser.close()

    for curve, poses in zip(curves, frames, strict=True):
        animate(curve, "d", poses)
    animate(surface.find(SVG + "ellipse"), "rx", shadows)
    # The static cover supplies the typography, colours and placement for both versions.
    holder = banner.find(f".//{SVG}svg[@class='atlas-sculpture']/..")
    original = holder.find(SVG + "svg")
    surface.attrib.update(original.attrib)
    holder.remove(original)
    holder.append(surface)
    ET.indent(banner)
    banner.write(ASSETS / "readme-hero-animated.svg", encoding="utf-8")


if __name__ == "__main__":
    main()
