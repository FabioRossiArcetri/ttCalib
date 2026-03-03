import pyvisa
import numpy as np
from configparser import ConfigParser


def getDataFileName(n):
    return n


class SignalGenerator(object):

    def __init__(self, configfile='TipTilt.ini'):

        parser = ConfigParser()
        parser.read(getDataFileName(configfile))

        self._fmin = eval(parser.get('tiptilt', 'MIN_FREQ'))
        self._maxVolt = eval(parser.get('tiptilt', 'MAX_VOLT'))
        self._minVolt = eval(parser.get('tiptilt', 'MIN_VOLT'))

        self.rm = pyvisa.ResourceManager()
        print(self.rm.list_resources(query='?*::INSTR'), flush=True)

        # Adjust IP as needed
        self.SignalGeneratorHandler = self.rm.open_resource(
            'TCPIP0::192.168.29.13::inst0::INSTR'
        )

        self.SignalGeneratorHandler.timeout = 20000

        ID = self.SignalGeneratorHandler.query('*IDN?')
        print("Connected to:", ID)

        # Reset and clear
        self.SignalGeneratorHandler.write('*RST')
        self.SignalGeneratorHandler.write('*CLS')

        # --- Startup configuration ---
        startUpCommandList = []
        startUpCommandList.append('OUTP1 OFF')
        startUpCommandList.append('OUTP2 OFF')
        startUpCommandList.append('SOUR1:FUNC SIN')
        startUpCommandList.append('SOUR2:FUNC SIN')

        self.applySGNCommandList(startUpCommandList)

        # Channel 1 default
        cList = self.getSGNConfigCommandListFull(
            1,
            self._fmin,
            0,
            1.0,
            0.0,
            self._minVolt,
            self._maxVolt
        )
        self.applySGNCommandList(cList)

        # Channel 2 default
        cList = self.getSGNConfigCommandListFull(
            2,
            self._fmin,
            90,
            1.0,
            0.0,
            self._minVolt,
            self._maxVolt
        )
        self.applySGNCommandList(cList)

    # ---------------------------------------------------------


    def getSGNConfigCommandListFull(self, ch, freq, ph, amp, off, vmin=None, vmax=None):
        cList = []

        # Frequency
        cList.append(f'SOUR{ch}:FREQ {freq:0.4f}')

        # Phase (0–360°)
        cList.append(f'SOUR{ch}:PHAS {ph:0.4f}DEG')

        # Amplitude (Vpp)
        cList.append(f'SOUR{ch}:VOLT {amp:0.4f}')

        # Offset
        cList.append(f'SOUR{ch}:VOLT:OFFS {off:0.4f}')

        # Tektronix AFG does not support voltage limit commands for normal output
        # Remove VOLT:LIM commands

        # Output ON
        cList.append(f'OUTP{ch} ON')

        print(cList)
        return cList
    

    # ---------------------------------------------------------

    def getSGNConfigCommandList(self, ch, freq, ph, amp, off):

        cList = []

        cList.append(f'SOUR{int(ch)}:FREQ {freq:0.4f}')
        cList.append(f'SOUR{int(ch)}:PHAS {ph:0.4f}DEG')
        cList.append(f'SOUR{int(ch)}:VOLT {amp:0.4f}')
        cList.append(f'SOUR{int(ch)}:VOLT:OFFS {off:0.4f}')

        # Phase sync (Tektronix equivalent)
        cList.append('PHAS:INIT')

        cList.append(f'OUTP{int(ch)} ON')

        print(cList)
        return cList

    # ---------------------------------------------------------

    def applySGNCommandList(self, cList):
        for cc in cList:
            self.sendWriteCommandSGN(cc)

    # ---------------------------------------------------------

    def sendWriteCommandSGN(self, command):

        # print('Executing:', command)

        self.SignalGeneratorHandler.write(command)

        # Tektronix error query
        err = self.SignalGeneratorHandler.query('SYST:ERR?')
        err = err.strip()

        if not err.startswith('0'):
            print("Instrument Error:", err)

    # ---------------------------------------------------------

    def close(self):
        self.SignalGeneratorHandler.close()
        self.rm.close()