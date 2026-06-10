import sys
import cv2
import numpy as np

def cross_correlation_2d(img, kernel):
    '''Given a kernel of arbitrary m x n dimensions, with both m and n being
    odd, compute the cross correlation of the given image with the given
    kernel, such that the output is of the same dimensions as the image and that
    you assume the pixels out of the bounds of the image to be zero. Note that
    you need to apply the kernel to each channel separately, if the given image
    is an RGB image.
    Inputs:
        img:    Either an RGB image (height x width x 3) or a grayscale image
                (height x width) as a numpy array.
        kernel: A 2D numpy array (m x n), with m and n both odd (but may not be
                equal).
    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    height, width, channels = img.shape

    h, w = kernel.shape

    h_offset = h//2
    w_offset = w//2

    cross_correlated_image = np.zeros((height, width, channels))

    for channel in range(channels):

        for i in range(width-2*w_offset):
            curr_col = w_offset + i
            for j in range(height-2*h_offset):
                curr_row = h_offset + j
                window = img[curr_row - h_offset : curr_row + h_offset +1,
                             curr_col - w_offset : curr_col + w_offset +1,
                             channel]
                correlation = 0

                ele_wise = np.multiply(kernel,window)
                correlation = np.sum(ele_wise)
                cross_correlated_image[curr_row, curr_col, channel] = correlation


    return cross_correlated_image


def convolve_2d(img, kernel):

    '''Use cross_correlation_2d() to carry out a 2D convolution.
    Inputs:
        img:    Either an RGB image (height x width x 3) or a grayscale image
                (height x width) as a numpy array.
        kernel: A 2D numpy array (m x n), with m and n both odd (but may not be
                equal).
    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''

    flipped_kernel= np.flip(kernel)

    convolved_image = cross_correlation_2d(img, flipped_kernel)

    return convolved_image


def gaussian_blur_kernel_2d(sigma, height, width):

    '''
        Return a Gaussian blur kernel of the given dimensions and with the given
        sigma. Note that width and height are different.
        Input:
            sigma:  The parameter that controls the radius of the Gaussian blur.
                    Note that, in our case, it is a circular Gaussian (symmetric
                    across height and width).
            width:  The width of the kernel.
            height: The height of the kernel.
        Output:
            Return a kernel of dimensions height x width such that convolving it
            with an image results in a Gaussian-blurred image.
        '''
    unnorm_gauss_kernel = np.empty((height, width))

    center_x = int(np.floor(width/2))
    center_y = int(np.floor(height/2))

    for i in range(height):
        for j in range(width):
            y = i - center_y
            x = j - center_x
            unnorm_gauss_kernel[i, j] = 1 / (2 * np.pi * sigma**2) * np.exp(- (x*x + y*y)/(2*sigma**2))

    factor = np.sum(unnorm_gauss_kernel)
    gauss_kernel = unnorm_gauss_kernel/factor

    return gauss_kernel


def low_pass(img, sigma, size):

    '''Filter the image as if its filtered with a low pass filter of the given
    sigma and a square kernel of the given size. A low pass filter supresses
    the higher frequency components (finer details) of the image.
    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    low_kernel = gaussian_blur_kernel_2d(sigma, size, size)
    low_image = convolve_2d(img, low_kernel)

    return low_image


def high_pass(img, sigma, size):

    '''Filter the image as if its filtered with a high pass filter of the given
    sigma and a square kernel of the given size. A high pass filter suppresses
    the lower frequency components (coarse details) of the image.
    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    high_image = np.subtract(img,low_pass(img, sigma, size))
    return high_image


def create_hybrid_image(img1, img2, sigma1, size1, high_low1, sigma2, size2,
        high_low2, mixin_ratio, scale_factor):
    '''This function adds two images to create a hybrid image, based on
    parameters specified by the user.'''
    high_low1 = high_low1.lower()
    high_low2 = high_low2.lower()

    if img1.dtype == np.uint8:
        img1 = img1.astype(np.float32) / 255.0
        img2 = img2.astype(np.float32) / 255.0

    if high_low1 == 'low':
        img1 = low_pass(img1, sigma1, size1)
    else:
        img1 = high_pass(img1, sigma1, size1)

    if high_low2 == 'low':
        img2 = low_pass(img2, sigma2, size2)
    else:
        img2 = high_pass(img2, sigma2, size2)

    img1 *=  (1 - mixin_ratio)
    img2 *= mixin_ratio
    hybrid_img = (img1 + img2) * scale_factor
    return (hybrid_img * 255).clip(0, 255).astype(np.uint8)
