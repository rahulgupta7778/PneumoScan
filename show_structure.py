import os

PROJECT_ROOT = os.getcwd()
OUTPUT_FILE = "project_structure.txt"

EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vscode",
    "node_modules"
}

EXCLUDED_FILES = {
    ".DS_Store"
}


def generate_tree(root, prefix=""):
    entries = sorted(
        os.listdir(root),
        key=lambda name: (
            not os.path.isdir(os.path.join(root, name)),
            name.lower()
        )
    )

    entries = [
        entry for entry in entries
        if entry not in EXCLUDED_DIRECTORIES
        and entry not in EXCLUDED_FILES
    ]

    lines = []

    for index, entry in enumerate(entries):
        path = os.path.join(root, entry)
        is_last = index == len(entries) - 1

        connector = "└── " if is_last else "├── "
        lines.append(prefix + connector + entry)

        if os.path.isdir(path):
            extension = "    " if is_last else "│   "
            lines.extend(
                generate_tree(path, prefix + extension)
            )

    return lines


tree = [
    os.path.basename(PROJECT_ROOT),
    *generate_tree(PROJECT_ROOT)
]

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(tree))

print(f"Directory structure saved successfully to: {OUTPUT_FILE}")