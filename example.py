def print_christmas_tree():
    num = 1
    row = 1
    max_rows = 32
    target = 1000

    while row <= max_rows and num <= target:
        width = 2 * row - 1
        spaces = max_rows - row

        line = ""
        for s in range(spaces):
            line += " "
        line += "  "

        for i in range(width):
            if num > target:
                break
            line += f"{num:4d}"
            num += 1

        print(line.strip())
        row += 1

    trunk_spaces = max_rows - 1
    print(" " * trunk_spaces + "  |  ")

if __name__ == "__main__":
    print_christmas_tree()
