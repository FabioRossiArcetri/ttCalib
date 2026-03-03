import math
# from numpy.linalg import inv  # In case scipy is not installed.
from scipy.linalg import eig, inv
import sys, os, time
import numpy as np

from skimage import measure
from skimage import data, color
from skimage.transform import hough_ellipse
from skimage.draw import ellipse_perimeter

def fitEllipse(x,y):
    x = x[:,np.newaxis]
    y = y[:,np.newaxis]
    D =  np.hstack((x*x, x*y, y*y, x, y, np.ones_like(x)))
    S = np.dot(D.T,D)
    C = np.zeros([6,6])
    C[0,2] = C[2,0] = 2; C[1,1] = -1
    E, V =  eig(np.dot(inv(S), C))
    n = np.argmax(np.abs(E))
    a = V[:,n]
    return a

def ellipse_center(a):
    b,c,d,f,g,a = a[1]/2, a[2], a[3]/2, a[4]/2, a[5], a[0]
    num = b*b-a*c
    x0=(c*d-b*f)/num
    y0=(a*f-b*d)/num
    return np.array([x0,y0])

def ellipse_angle_of_rotation( a ):
    b,c,d,f,g,a = a[1]/2, a[2], a[3]/2, a[4]/2, a[5], a[0]
    return 0.5*np.arctan(2*b/(a-c))

def ellipse_axis_length( a ):
    b,c,d,f,g,a = a[1]/2.0, a[2], a[3]/2, a[4]/2, a[5], a[0]
    up = 2.0*(a*f*f+c*d*d+g*b*b-2.0*b*d*f-a*c*g)
    down1=(b*b-a*c)*( (c-a)*np.sqrt(1+4*b*b/((a-c)*(a-c)))-(c+a))
    down2=(b*b-a*c)*( (a-c)*np.sqrt(1+4*b*b/((a-c)*(a-c)))-(c+a))
    res1=np.sqrt(abs(np.float64(up)/np.float64(down1)))
    res2=np.sqrt(abs(np.float64(up)/np.float64(down2)))
    return np.array([res1, res2])

def ellipse_angle_of_rotation2( a ):
    b,c,d,f,g,a = a[1]/2.0, a[2], a[3]/2.0, a[4]/2.0, a[5], a[0]
    if b == 0:
        if a > c:
            return 0.0
        else:
            return np.pi/2.0
    else:
        if a > c:
            return np.arctan(2.0*b/(a-c))/2.0
        else:
            return np.pi/2.0 + np.arctan(2.0*b/(a-c))/2.0

def eccentricity(ellipse):
    axes = ellipse_axis_length( ellipse )
    s = 1.0
    if axes[0]<axes[1]:
        s = -1.0
    return s*np.sqrt( 1.0 - (np.min(axes)/np.max(axes))**2.0)

def circularDefect(ellipse):
    axes = ellipse_axis_length( ellipse )
    #s = 1.0
    # if axes[0]<axes[1]:
    #  s = -1.0
    # return s* ( np.max(axes) - np.min(axes) ) / (np.max(axes))
    return (axes[0] - axes[1] ) / (np.max(axes))

def getPhi(ellipse):
    phi = ellipse_angle_of_rotation( ellipse )
    if phi<-np.pi:
        phi = phi + np.pi
    if phi>np.pi:
        phi= phi - np.pi
    return phi

def getDiameter(ellipse):
    axes = ellipse_axis_length( ellipse )
    return (axes[0]+axes[1])

