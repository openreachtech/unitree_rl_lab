import os
from glob import glob

from setuptools import setup

package_name = "aliengo_z1_nav_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "params"), glob("params/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Aliengo + Z1 robot layer for the vlfm_nav stack (welding demo).",
    license="BSD-3-Clause",
    entry_points={"console_scripts": [
        "map_keeper = aliengo_z1_nav_bringup.map_keeper:main",
        "scan_fill = aliengo_z1_nav_bringup.scan_fill:main",
        "pose_check = aliengo_z1_nav_bringup.pose_check:main",
    ]},
)
