def clean_borders(binary, margin = 10):
    binary[:margin, :] = True
    binary[-margin:, :] = True
    binary[:, :margin] = True
    binary[:, -margin:] = True

    return binary
