from skimage.morphology import skeletonize

def structure_extraction_pipeline(img):
    print("Skeletonizing maze...")
    skeleton = skeletonize(img)

    return skeleton
