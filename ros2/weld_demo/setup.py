from setuptools import setup

package_name = "weld_demo"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "reach_check = weld_demo.reach_check:main",
            "weld_once = weld_demo.weld_once:main",
            "approach = weld_demo.approach:main",
            "demo = weld_demo.demo:main",
        ],
    },
)
