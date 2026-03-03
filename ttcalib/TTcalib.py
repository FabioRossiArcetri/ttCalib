import sys
import matplotlib
matplotlib.use('Qt5Agg')

from PyQt5 import QtCore, QtWidgets

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from matplotlib.pyplot import imsave

import os, time, warnings
import datetime
from configparser import ConfigParser

import math
import numpy as np
import matplotlib.pyplot as plt
import astropy.io.fits as pyfits

import scipy
from scipy import misc
from imageio import imwrite
from skimage import measure
from skimage import data, color
from skimage.transform import hough_ellipse
from skimage.draw import ellipse_perimeter
from skimage.morphology import *

from TTTable import *
from ellipse import *

# import pypylon.pylon as pylon
from pymba_utils import *
from signalGenerator import *

import cv2
from scipy import optimize

warnings.simplefilter("ignore")

def paramsToVerts(side, alpha, offX, offY):
    sdiag = np.sqrt(2.0) * side / 2.0
    vcoords1x = np.cos(np.pi/4.0+alpha) * sdiag + offX
    vcoords1y = np.sin(np.pi/4.0+alpha) * sdiag + offY
    vcoords2x = np.cos(3*np.pi/4.0+alpha) * sdiag + offX
    vcoords2y = np.sin(3*np.pi/4.0+alpha) * sdiag + offY
    vcoords3x = np.cos(5*np.pi/4.0+alpha) * sdiag + offX
    vcoords3y = np.sin(5*np.pi/4.0+alpha) * sdiag + offY
    vcoords4x = np.cos(7*np.pi/4.0+alpha) * sdiag + offX
    vcoords4y = np.sin(7*np.pi/4.0+alpha) * sdiag + offY
    return np.asarray([vcoords1x, vcoords1y, vcoords2x, vcoords2y, vcoords3x, vcoords3y, vcoords4x, vcoords4y])

def objective_function(xx, *args):
    return np.sqrt(np.sum(np.square(np.asarray(args)-paramsToVerts(*xx)))/4.0)


def findPoints2(img1, th=1000):
    img1 = np.where(img1>th, 1, 0)
    mx = int(img1.shape[0]/2)
    my = int(img1.shape[1]/2)
    sizes = [np.count_nonzero(img1[0:mx, 0:my]), np.count_nonzero(img1[0:mx, my:2*my]), 
             np.count_nonzero(img1[mx:2*mx, my:2*my]), np.count_nonzero(img1[mx:2*mx, 0:my])]
    y_center1, x_center1 = np.argwhere(img1[0:mx, 0:my]>=1).sum(0)/sizes[0]
    y_center2, x_center2 = np.argwhere(img1[0:mx, my:2*my]>=1).sum(0)/sizes[1]
    y_center3, x_center3 = np.argwhere(img1[mx:2*mx, my:2*my]>=1).sum(0)/sizes[2]
    y_center4, x_center4 = np.argwhere(img1[mx:2*mx, 0:my]>=1).sum(0)/sizes[3]
    coords = [[x_center4, y_center4+mx], [x_center3+my, y_center3+mx], [x_center2+my, y_center2],  [x_center1, y_center1]]
    img = img1.astype(np.uint8)
    ncoords = np.asarray(coords)
    x0 = np.asarray([1000., 0.0, 1000.,1000.]) 
    pps = ([ncoords[2][0],ncoords[2][1], ncoords[1][0],ncoords[1][1], ncoords[0][0],ncoords[0][1], ncoords[3][0],ncoords[3][1]])
    res = optimize.minimize(objective_function, x0, args=pps, method='Nelder-Mead')
    print(res)
    avgDiam = np.sqrt(np.average(sizes)/np.pi)*2
    return res.x, ncoords, avgDiam, img


def findPoints(img1, th=100):
    img1 = np.where(img1>th, 1, 0)
    outputImg8U = cv2.convertScaleAbs(img1, alpha = (255.0))
    img = outputImg8U.copy()
    img = np.where(img>128, 255, 0)
    img = img.astype(np.uint8)
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold=0
    params.maxThreshold=255
    params.filterByArea = True
    params.minArea=1000
    params.maxArea=1000000
    params.filterByCircularity = False
    params.filterByInertia = False
    params.filterByConvexity = False
    params.filterByColor=False
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(img)
    coords = []
    sizes = []
    for pp in keypoints:    
        coords.append(pp.pt)
        sizes.append(pp.size)
    ncoords = np.asarray(coords)
    x0 = np.asarray([1000., 0.0, 1000.,1000.]) 
    pps = ([ncoords[2][0],ncoords[2][1], ncoords[1][0],ncoords[1][1], ncoords[0][0],ncoords[0][1], ncoords[3][0],ncoords[3][1]])
    res = optimize.minimize(objective_function, x0, args=pps, method='Nelder-Mead')
    print(res)
    avgDiam = np.average(sizes)
    return res.x, ncoords, avgDiam, img


# rx, ncoords = findPoints(img1)
#vvo = paramsToVerts(rx[0], rx[1], rx[2], rx[3])
#print(vvo)
#print(ncoords[2], ncoords[1], ncoords[0], ncoords[3])

# generic function to tune a parameter
def getDataFileName(n):
    return n


class TipTiltCalibrator(object):
    
    def __init__(self, configfile = 'TipTilt.ini'):
        parser = ConfigParser()        
        parser.read( getDataFileName(configfile) )
        self.cam = None
        self.channels = eval(parser.get('calibration', 'channels'))
        self.enableGraphics   = eval(parser.get('calibration', 'enableGraphics'))
        self.checkCalib   = eval(parser.get('calibration', 'checkCalib'))
        self.calibPath   = eval(parser.get('calibration', 'calibPath'))
        self.onlyVisor   = eval(parser.get('calibration', 'onlyVisor'))
        self.checkEllipse   = eval(parser.get('calibration', 'checkEllipse'))
        self.saveImages   = eval(parser.get('calibration', 'saveImages'))
        self.saveAllImages   = eval(parser.get('calibration', 'saveAllImages'))
        self.imgFolderOrig   = eval(parser.get('calibration', 'imgFolder'))
        self.imgFolder   = eval(parser.get('calibration', 'imgFolder'))
        self.inCalibFolder   = eval(parser.get('calibration', 'inCalibFolder'))
        self.misalignmentAngle   = eval(parser.get('calibration', 'misalignmentAngle'))
        self.oneLabdaOverD   = eval(parser.get('calibration', 'oneLabdaOverD'))
        self.circleMaxDefect   = eval(parser.get('calibration', 'circleMaxDefect'))
        self.peakThreshold   = eval(parser.get('calibration', 'peakThreshold'))
        self.phaseMaxError   = eval(parser.get('calibration', 'phaseMaxError'))
        self.exposureTimeMicroSec   = eval(parser.get('calibration', 'exposureTimeMicroSec'))
        self.baseAmp = eval(parser.get('calibration', 'baseAmp'))
        self.minRefDiameter = eval(parser.get('calibration', 'minRefDiameter'))
        self.maxAmp = eval(parser.get('calibration', 'maxAmp'))
        self.diameterTolerance = eval(parser.get('calibration', 'diameterTolerance'))
        self.baseOff = eval(parser.get('calibration', 'baseOff'))
        self.baseOffVect = [self.baseOff, self.baseOff]
        self.fmin = eval(parser.get('calibration', 'fmin'))
        self.fmax = eval(parser.get('calibration', 'fmax'))
        self.freqVect = eval(parser.get('calibration', 'freqVect'))
        self.circleAmpVect = eval(parser.get('calibration', 'circleAmpVect'))
        self.amin = eval(parser.get('calibration', 'amin'))
        self.amax = eval(parser.get('calibration', 'amax'))
        self.astep = eval(parser.get('calibration', 'astep'))        
        self._global_fmin   = eval(parser.get('tiptilt', 'MIN_FREQ'))
        self._maxVolt   = eval(parser.get('tiptilt', 'MAX_VOLT'))
        self._minVolt   = eval(parser.get('tiptilt', 'MIN_VOLT'))
        self.settlingTime = eval(parser.get('tiptilt', 'settlingTime'))

        
    # inputRange vector:
    # [0] minimum allowed value for the parameter
    # [1] maximum allowed value for the parameter
    # [2] initial step
    # [3] maximum step
    # [4] initial parameter value
    def tuneParameter(self, inputRange, applyInput, measureOutput, outputEpsilon, maxIter):
        i=0
        currInputStep = inputRange[2]
        maxInputStep = inputRange[3]
        direction = 1.0
        prevOutputValue = None
        prevInputValue = None
        currInputValue = inputRange[4]
        deltaOutput = 0
        stepFactor = 0.5
        while True:
            applyInput(currInputValue)
            currOutputValue=measureOutput()
            if abs(currOutputValue)<outputEpsilon:
                print('Minimization Succeed')
                return True

            if i>maxIter:
                print('Minimization Failed (A)')
                return False

            if i>0:
                deltaOutput = currOutputValue - prevOutputValue
                stepFactor = 0.6 * min(abs(currOutputValue)/abs(deltaOutput), 2.0)

            if prevOutputValue != None:
                if ( abs(currOutputValue)>abs(prevOutputValue) or \
                   currOutputValue*prevOutputValue<0.0 ):
                    direction *= -1.0
                currInputStep *= stepFactor

            currInputStep = min(currInputStep, maxInputStep )
            #else do nothing, keep going with the current step and direction
            currInputValue += direction*currInputStep
            if currInputValue<inputRange[0] or currInputValue>inputRange[1]:
                print('Minimization Failed (B)')
                return False
            i+=1
            prevOutputValue = currOutputValue
            prevInputValue = currInputValue

        
    def validFreq(self, freq):
        if freq<=self.fmax and freq>=self.fmin:
            return True
        else:
            return False


    def validAmplitudes(self, ampVect, offVect):
        for (amp, off) in zip(ampVect, offVect):
            if amp>self.maxAmp or -amp/2+off<self._minVolt or amp/2+off>self._maxVolt:
                return False
        return True


    def initSignalGenerator(self):
        self.signalGen = SignalGenerator()


    def closeSignalGenerator(self):        
        self.signalGen.close()


    def applyTTConfiguration( self, freq, ampVect, offVect, phaseVect):
        if not self.validFreq(freq):
            print('Invalid frequency')
            return
        if not self.validAmplitudes(ampVect, offVect):
            print('Invalid aplitudes:', ampVect)
            return        
        self.currentFreq = freq
        self.currentAmpVect = ampVect
        self.currentPhaseVect = phaseVect
        self.currentOffVect = offVect
        for i in range(self.channels):
            cl = self.signalGen.getSGNConfigCommandList(i+1, 
                                                        self.currentFreq, 
                                                        self.currentPhaseVect[i], 
                                                        self.currentAmpVect[i], 
                                                        self.currentOffVect[i])
            self.signalGen.applySGNCommandList(cl)
        time.sleep(self.settlingTime)

        
    def displayFrame(self, imgData, mask=None):
        if mask is None:
            self.fig1.canvas.figure.clf()
            plt.imshow(imgData.squeeze())
            plt.colorbar() 
            self.fig1.canvas.draw()
            self.fig1.canvas.flush_events()
            plt.show()
            plt.pause(0.1)
        else:
            self.ax1.imshow(imgData.squeeze())
            self.ax2.imshow(mask.squeeze())
            self.fig2.canvas.draw()
            self.fig2.canvas.flush_events()
            plt.show()
            plt.pause(0.1)


    def getEllipse(self, frame, peakTh, show=True):
        print(frame.shape)
        # frame = np.squeeze(frame, axis=2)
        max_value = np.max(frame)
        dataf = frame.astype(float)
        dataf *= (1.0/max_value)
        one_filter = disk(1)
        frame = erosion(dataf, one_filter)
        if self.cam:
            print("img max:", max_value, self.cam.get_exposure_time())
        max_value = np.max(frame)
        indices = np.where( frame >= max_value*peakTh )
        indicesNot = np.where( frame < max_value*peakTh )
        ellipse = fitEllipse( indices[0], indices[1] )
        if show:
            center = ellipse_center( ellipse )
            phi = ellipse_angle_of_rotation( ellipse )
            axes = ellipse_axis_length( ellipse )
            dataf = frame.astype(float)
            np.clip(dataf, 0, 4096, out=dataf)
            frame8 = (255.0*dataf/max_value).astype(np.uint8)
            frame_color = color.gray2rgb(frame8)
            image_rgb = frame_color.copy()
            image_rgb[indices] = ( 255, 255, 255 )
            image_rgb[indicesNot] = ( 0,0,0 )
            imageCropped1 = image_rgb.copy()
            imageCropped2 = frame_color.copy()
            if not math.isnan(axes[0]) and not math.isnan(axes[1]):
                cy, cx = ellipse_perimeter(int(center[0])+1, int(center[1])+1, int(axes[0]), int(axes[1]), -phi)
                image_rgb[cy, cx] = (0, 255, 0)
                frame_color[cy, cx] = (255, 0, 0)
                frame8[cy, cx] = 255
                side_1 = int(max(25, 4*max(axes[0], axes[1])))
                imageCropped1 = image_rgb[ int(center[0]-side_1):int(center[0]+side_1), int(center[1]-side_1):int(center[1]+side_1) ].copy()
                frameCropped = frame[ int(center[0]-side_1):int(center[0]+side_1), int(center[1]-side_1):int(center[1]+side_1) ].copy()
                imageCropped2 = frame8[ int(center[0]-side_1):int(center[0]+side_1), int(center[1]-side_1):int(center[1]+side_1) ].copy()

            if self.enableGraphics:
#                self.fig2.canvas.figure.clf()
                self.ax1.set_title('Pixels over threshold)')
                self.ax1.imshow(imageCropped1.squeeze())
                self.ax2.set_title('Original picture')
                self.ax2.imshow(imageCropped2.squeeze())
                self.fig2.canvas.draw()
                self.fig2.canvas.flush_events()
                plt.show()
                plt.pause(0.1)

        return ellipse

    def isCircle(self, ellipse):
        dd = circularDefect(ellipse)
        return abs(dd) < self.circleMaxDefect

    def acquireEllipse(self, show=True, filename=''):
        if filename != '':
            print('AA')
            hdulist = pyfits.open(filename)
            print(hdulist.info())
            frame = hdulist[0].data
            del hdulist
        else:
            frame = self.getCameraFrame()
            if self.saveAllImages:
                self.saveImage( self.circleAmp, self.currentFreq, self.ImageCount )
                self.ImageCount += 1
        ellipse = self.getEllipse(frame, self.peakThreshold, show)
#        ellipse = None
        return ellipse
    
    # functions to optimize phase
    def changePhase(self, th):
        phaseVect = [self.basePhaseVect[0]-th, self.basePhaseVect[1]]
        self.applyTTConfiguration(self.currentFreq, self.currentAmpVect, self.baseOffVect, phaseVect)

    def measureEllipseAngle(self):
        ellipse = self.acquireEllipse()
        currCircularDefect = circularDefect(ellipse)
        phi = getPhi(ellipse)*180.0/np.pi
        if abs(currCircularDefect)>self.circleMaxDefect:
            dd = phi-self.misalignmentAngle
            if dd>180:
                dd-=180
            if dd<-180:
                dd+=180
            print('phi', dd)
            return dd
        else:
            return 0.0
    
    def tunePhase(self, phError, iterations=10, basePhase=[0,90]):
        return self.tuneParameter([-120.0, 120.0, 4.0, 10.0, 0.0], self.changePhase, self.measureEllipseAngle, phError, iterations)

    # functions to optimize size
    def measureRadius(self):
        ellipse = self.acquireEllipse()
        deltaDiam = getDiameter(ellipse) - self.refDiameter
        defect = circularDefect(ellipse)
        print('deltaDiam:', deltaDiam, ' defect:', defect)
        s = 1.0
        if deltaDiam<0:
            s = -1.0
        return deltaDiam

    def changeAmplitudeScale(self, scale):
        ampVect = [scale*self.savedAmpVect[0], scale*self.savedAmpVect[1]]
        self.applyTTConfiguration(self.currentFreq, ampVect, self.baseOffVect, self.currentPhaseVect)

    def tuneAmplitude(self, amp, tol, iterations=10):
        return self.tuneParameter([0.0, 5.0, 0.4, 1.0, 1.0], self.changeAmplitudeScale, self.measureRadius, tol, iterations)

    # functions to optimize shape
    def measureRoundness(self):
        ellipse = self.acquireEllipse()
        cd = circularDefect(ellipse)
        print("Circular defect: " + str(cd))
        return cd

    def changeAmplitudeSkew(self, s):
        ampVect = [self.savedAmpVect[0], (1.0+s)*self.savedAmpVect[1]]
        self.applyTTConfiguration(self.currentFreq, ampVect, self.baseOffVect, self.currentPhaseVect)

    def tuneShape(self, iterations):            
        return self.tuneParameter([-6.0, 6.0, 0.15, 1.0, 0.0], self.changeAmplitudeSkew, self.measureRoundness, self.circleMaxDefect, iterations)

    def saveImageName(self, imgName, diam, defect):
        self.createTN()
        frame = self.getCameraFrame()
        print(frame.shape)
        hdu = pyfits.PrimaryHDU(frame[:,:])
        hdulist = pyfits.HDUList([hdu])
        hdulist[0].header['diameter_pixels'] = diam
        hdulist[0].header['ellicpticity'] = 1.0+defect
        print(self.imgFolder)
        print(imgName)
        
        fullImgName = os.path.join(self.imgFolder, imgName)
        hdulist.writeto(fullImgName)
        print("%s saved" % imgName)
        del hdulist

    def saveImage(self, i,j, count=-1):
        frame = self.getCameraFrame()
        print(frame.shape)
        hdu = pyfits.PrimaryHDU(frame[:,:])
        hdulist = pyfits.HDUList([hdu])
        imgName = "ttCalibImageBase_%d_%d.fits" % (i, j)
        if count>=0:
            imgName = "ttCalibImageBase_%d_%d_%d.fits" % (i, j, count)
        fullImgName = os.path.join(self.imgFolder, imgName)
        hdulist.writeto(fullImgName)
        print("%s saved" % imgName)
        max_value = np.max(frame)
        indices = np.where( frame >= max_value*self.peakThreshold )
        indicesNot = np.where( frame < max_value*self.peakThreshold )
        ellipse =fitEllipse( indices[0], indices[1] )
        center = ellipse_center( ellipse )
        phi = ellipse_angle_of_rotation( ellipse )
        axes = ellipse_axis_length( ellipse )
        dataf = frame.astype(float)
        np.clip(dataf, 0, 4096, out=dataf)
        frame8 = (255.0*dataf/max_value).astype(np.uint8)
        frame_color = color.gray2rgb(frame8)
        try:
            image_rgb = frame_color.copy()
            image_rgb[indices] = ( 255, 255, 255 )
            image_rgb[indicesNot] = ( 0,0,0 )
            imageCropped1 = image_rgb.copy()
            imageCropped2 = frame_color.copy()
            if not math.isnan(axes[0]) and not math.isnan(axes[1]):
                cy, cx = ellipse_perimeter(int(center[0])+1, int(center[1])+1, int(axes[0]), int(axes[1]), -phi)
                image_rgb[cy, cx] = (0, 255, 0)
                #frame_color[cy, cx] = (255, 0, 0)
                frame8[cy, cx] = 0
                imageCropped1 = image_rgb[ int(center[0])+1-2*int(axes[0]):int(center[0])+1+2*int(axes[0]), int(center[1])+1-2*int(axes[1]):int(center[1])+1+2*int(axes[1]) ].copy()
                imageCropped2 = frame8[ int(center[0])+1-2*int(axes[0]):int(center[0])+1+2*int(axes[0]), int(center[1])+1-2*int(axes[1]):int(center[1])+1+2*int(axes[1]) ].copy()
            imgName = "ttCalibImageEllipse_%d_%d.png" % (i, j)
            if count>=0:
                imgName = "ttCalibImageEllipse_%d_%d_%d.png" % (i, j, count)
            fullImgName = os.path.join(self.imgFolder, imgName)
            imwrite(fullImgName, imageCropped2.squeeze())
        except:
            print("ellipse fitting failed")

        max_value = np.max(frame)
        dataf = frame.astype(float)
        np.clip(dataf, 0, 4096, out=dataf)
        frame8 = (255.0*dataf/max_value).astype(np.uint8)
        frame_color = color.gray2rgb(frame8)
        if count>=0:
            imgName = "ttCalibImage_%d_%d_%d.png" % (i, j, count)
        imgName = "ttCalibImage_%d_%d.png" % (i, j)
        fullImgName = os.path.join(self.imgFolder, imgName)
        imsave(fullImgName, frame_color.squeeze())
        print("%s saved" % imgName)
        del hdulist



    def doCheckEllipse(self):
        ellipse = self.acquireEllipse()
        diameter = getDiameter(ellipse)
        defect = circularDefect(ellipse)
        phase = getPhi(ellipse) * 180.0 / np.pi

        print('circular defect: ', defect)

        print('diameter: ', diameter)

        print(' phi:', phase)
        return diameter, defect, phase

#        return 0,0,0

    def setTT(self, amp, freq, table):
        freq = float(freq)
        amp  = float(amp)
        xoffset = 0.0
        yoffset = 0.0
        print("Setting: x: %5.2f y: %5.2f amp: %5.2f f: %5.2f" % (float(xoffset), float(yoffset), float(amp), float(freq)))
        if freq==0:
            print('Frequency is zero, aborting')
            return

        print('Setting Amp=', amp,' freq=', freq, ' xoffset=', xoffset, ',yoffset=', yoffset)
        a1,a2,p1 = table.get_values( amp, freq )
        p2 = 90.0
        self.savedAmpVect = [a1, a2]
        self.savedPhaseVect = [p1, p2]
        off1,off2 = 5., 5.
        print('Setting amplitudes:', a1, a2)
        print('Setting offsets:', off1,off2)
        low_freq = ( freq, freq )
        # ???
        # low_amp =  ( float(a1)/2.0, float(a2)/2.0)
        low_amp =  [ float(a1), float(a2)]
        low_offset = [ float(off1), float(off2)]
        low_phase = [ float(p1), float(p2)]
        
        self.applyTTConfiguration(freq, low_amp, low_offset, low_phase)
        

    def initCamera(self):
        self.cam = VimbaWrapper()
        self.cam.initialize(self.exposureTimeMicroSec)

        # Optional trigger configuration
        try:
            self.cam.configure_trigger()
        except:
            pass

        print("Exposure time (us):", self.cam.get_exposure_time())


    def getCameraFrame(self):
        if self.cam:
            return self.cam.get_frame()
        else:
            return None

    def setExposureTime(self, exposure):
        self.exposureTimeMicroSec = exposure
        if self.cam:
            self.cam.set_exposure_time(exposure)
            time.sleep(0.1)

    def stopCamera(self):
        if self.cam:
            self.cam.close()
        
    def createTN(self):
        dt = datetime.datetime.now()
        self.tracking = "%04d%02d%02d_%02d%02d%02d" % (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        self.imgFolder = os.path.join(self.imgFolderOrig, self.tracking)
        self.outCalibFileName = os.path.join(self.imgFolder, 'calib.npy')
        self.inCalibFileName = os.path.join(self.inCalibFolder, 'calib.npy')
        os.mkdir(self.imgFolder)
        print(self.tracking)
        
        
    def execute(self, withCamera=True, withInputs=True):

        self.refDiameter = self.minRefDiameter
        # self.createTN()

        if self.enableGraphics:
            plt.ion()         
            if not self.onlyVisor or self.checkEllipse or True: # !!!!!!!!!!!!!!!
                self.fig2, (self.ax1, self.ax2) = plt.subplots(ncols=2, nrows=1, figsize=(20, 10))
            else:
                self.fig1, self.ax0 = plt.subplots(ncols=1, nrows=1, figsize=(60, 60))

        self.ImageCount = 0
        self.circleAmp = 2.0
        self.currentFreq = 100.0
        self.currentPhaseVect = [0.0, 90.0]
        self.currentAmpVect = [1.0, 1.0]
        self.savedAmpVect = [1.0, 1.0]
        self.basePhaseVect = [0.0, 90.0]
        self.savedPhaseVect = [0.0, 90.0]
        self.peakThreshold = self.peakThreshold

        a1 = [1.0] * len(self.freqVect)
        a2 = [1.0] * len(self.freqVect)
        thFunct = [0.0] * len(self.freqVect)
        lastRefAmp = self.baseAmp
        lastDiameter = 0

        tabella = np.zeros((5,len(self.circleAmpVect), len(self.freqVect) ), dtype=np.double)
        print('tabella shape: ', tabella.shape)
        print('tabella[0] shape: ', tabella[0].shape)
        print('tabella[0][0]', tabella[0][0].shape)

        if withInputs:
            self.initSignalGenerator() 
        if withCamera:
            self.initCamera()
        time.sleep(2.0)
        self.setExposureTime(self.exposureTimeMicroSec)

        ii=0
        while self.onlyVisor:
            i_ff = 0
            i_a1 = 0
            i_a2 = 0
            o_a1 = 0
            o_a2 = 0
            i_ph = 0

            if self.checkEllipse:
                ii+=1
                if withInputs:
                    i_ff = float(input("Freq:"))
                    i_a1 = float(input("A1:"))
                    i_a2 = float(input("A2:"))
                    o_a1 = float(input("O1:"))
                    o_a2 = float(input("O2:"))
                    i_ph = float(input("PH:"))
                    phaseVect = [self.basePhaseVect[0], self.basePhaseVect[1]-i_ph]
                    self.applyTTConfiguration(i_ff, [i_a1, i_a2], [o_a1, o_a2], phaseVect)
               
                a_, b_, c_ = self.doCheckEllipse()
                                
                do_save = int(input("Save?:"))
                if do_save and self.cam:
                    self.saveImageName('img_'+str(i_ff)+'_'+str(i_a1)+'_'+str(i_a2)+'_'+str(i_ph), a_, b_)
                    
                # if ii==3 and self.saveImages:
                #     self.saveImage(0,ii)
            else:
                ii+=1
                if withInputs:
                    i_ff = float(input("Freq:"))
                    i_a1 = float(input("A1:"))
                    i_a2 = float(input("A2:"))
                    o_a1 = float(input("O1:"))
                    o_a2 = float(input("O2:"))
                    i_ph = float(input("PH:"))
                    phaseVect = [self.basePhaseVect[0], self.basePhaseVect[1]-i_ph]
    #                self.applyTTConfiguration(i_ff, [i_a1, i_a2], self.baseOffVect, phaseVect)
                    self.applyTTConfiguration(i_ff, [i_a1, i_a2], [o_a1, o_a2], phaseVect)

                expTime = input("exposure time (ms) (default:{})".format(self.exposureTimeMicroSec/1000))
                if expTime :
                    self.exposureTimeMicroSec=float(expTime)*1000
                    self.setExposureTime(self.exposureTimeMicroSec)
                ff = self.getCameraFrame()
                print('ff.shape', ff.shape)
                if self.enableGraphics and self.cam:
                    i_th = float(input("Threshold (0..4095): "))
                    rx, ncoords, avgD, mask = findPoints2(ff, i_th)
                    vvo = paramsToVerts(rx[0], rx[1], rx[2], rx[3])
                    print(vvo[0], vvo[1], vvo[2], vvo[3], vvo[4], vvo[5], vvo[6], vvo[7])
                    print(ncoords[2][0], ncoords[2][1],ncoords[1][0],ncoords[1][1], ncoords[0][0],ncoords[0][1], ncoords[3][0], ncoords[3][1])
                    #TOPRETIFY
                    print('mean X position' ,np.mean(ncoords[:,0]))
                    print('mean Y pisition' ,np.mean(ncoords[:,1]))
                    print('Separation', rx[0])
                    print('Avg Diameter', avgD)
                    print('Separation/Diameter ratio', rx[0]/avgD)
                    self.displayFrame(ff, mask)

                do_save = int(input("Save?:"))
                if do_save and self.cam:
                    self.saveImageName('img_'+str(i_ff)+'_'+str(i_a1)+'_'+str(i_a2)+'_'+str(i_ph), 0, 0)
                
                    
        for j, circleAmp in enumerate(self.circleAmpVect):
            for i, ff in enumerate(self.freqVect):
                tabella[2][j][i] = np.nan
                tabella[0][j][i] = np.nan
                tabella[1][j][i] = np.nan
                tabella[3][j][i] = np.nan
                tabella[4][j][i] = np.nan

        calibData = dict()
        calibData['amp'] = np.asarray(self.circleAmpVect)
        calibData['freq'] = np.asarray(self.freqVect)
        calibData['tab'] = np.asarray(tabella)
        self.createTN()
        np.save('calib.npy', calibData)
        np.save( self.outCalibFileName, calibData)

        self.circleAmp = 2.0
        currentTTTable = None
        if self.checkCalib:
#            print(calib.getnewTTcalibFile())
            currentTTTable = TTTable( self.calibPath + '/calib.npy');

        # sys.exit()
        for j, circleAmp in enumerate(self.circleAmpVect):
            K=1.0
            self.circleAmp = circleAmp
            self.refDiameter = 2.0 * self.oneLabdaOverD * circleAmp
            self.diameterToleranceInPixels = self.diameterTolerance * self.refDiameter
            for i, ff in enumerate(self.freqVect):
                # what is above these 2 limits will not be executed
                if ff>200 and circleAmp>30.0:
                    continue
                if ff>500 and circleAmp>10.0: # 1000
                    continue
                if ff>1000 and circleAmp>6.0: # 1500
                    continue

                self.currentFreq = ff

                print('Frequency:..................', ff)

                if self.checkCalib:
                    self.setExposureTime( (circleAmp/3) * 20.0 * 1e6 / float(max(self.currentFreq, 2000)))
                    self.setTT( circleAmp, self.currentFreq, currentTTTable)
                    ellipse = self.acquireEllipse()
                else:
                    
                    self.setExposureTime(  (1) * 1e6 * 20.0 / float(max(self.currentFreq,2000)))

                    ampVect = [self.baseAmp, self.baseAmp, self.baseAmp]

                    self.applyTTConfiguration(ff, [ampVect[0], ampVect[1]], self.baseOffVect, self.currentPhaseVect)
                    self.savedAmpVect = self.currentAmpVect
                    self.tuneAmplitude( self.savedAmpVect, self.diameterToleranceInPixels, 15 )
                    self.savedAmpVect = self.currentAmpVect

                    self.setExposureTime(  (1) * 1e6 * 20.0 / float(max(self.currentFreq,2000)))

                    ampVect = self.currentAmpVect
                    self.applyTTConfiguration(ff, [ampVect[0], 1.5*max(ampVect)], self.baseOffVect, self.currentPhaseVect)
                    self.savedAmpVect = self.currentAmpVect

                    self.tunePhase(self.phaseMaxError, 20)
                    self.savedPhaseVect = self.currentPhaseVect
                    phase2 = thFunct[i] = self.savedPhaseVect[0]
                    print("Optimized phase:", phase2)
                    self.tuneShape(20)

                    self.setExposureTime( (circleAmp/3) * 20e6 / float(max(self.currentFreq, 2000)))

                    self.savedAmpVect = self.currentAmpVect
                    self.tuneAmplitude( self.savedAmpVect, self.diameterToleranceInPixels, 15)
                    self.savedAmpVect = self.currentAmpVect

                    ellipse = self.acquireEllipse()
                    self.peakThreshold = self.peakThreshold

                a1[i] = self.currentAmpVect[0]
                a2[i] = self.currentAmpVect[1]
                phase2 = thFunct[i] = self.savedPhaseVect[0]

                tabella[2][j][i] = phase2
                tabella[0][j][i] = a1[i]
                tabella[1][j][i] = a2[i]
                tabella[3][j][i] = circularDefect(ellipse)
                tabella[4][j][i] = getDiameter(ellipse)
                print('Result Figures:')
                print('circular defect: ', tabella[3][j][i])
                expetecDiam = self.oneLabdaOverD*2*circleAmp
                print('diameter, expected, rel. error: ', tabella[4][j][i], expetecDiam, (expetecDiam - tabella[4][j][i])/expetecDiam)
                print('--------------------------------------------------------')
                if self.saveImages:
                    self.saveImage( circleAmp, self.currentFreq )

            calibData['tab'] = np.asarray(tabella)
            np.save('calib.npy', calibData)
            np.save( self.outCalibFileName, calibData)

            print('Estimated th: ', str(thFunct))
            print('Estimated a1: ', str(a1))
            print('Estimated a2: ', str(a2))

        calibData['tab'] = np.asarray(tabella)
        np.save('calib.npy', calibData)
        np.save( self.outCalibFileName, calibData)

        self.stopCamera()
        self.closeSignalGenerator()


        # to read back the data:
        # dd = np.load("ttCalib_00.npy")
        # self.freqVect = dd.item().get('freq')
        # tabella = dd.item().get('tab')
        # tabella[0][ampIndex][freqIndex] = thFunct[i]
        # tabella[1][ampIndex][freqIndex] = a1[i]
        # tabella[2][ampIndex][freqIndex] = a2[i]

