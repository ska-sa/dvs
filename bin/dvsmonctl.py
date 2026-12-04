'''
    Automate standard tasks when a new interactive monctl session is started for the DVS system
    1. Import the CAM console framework
    2. Tool to reset the link to the LMC e.g. after a crash.
    
    NB: This file is to be deployed on the monctl.mkat-rts server.
    
    Use as follows:
        import katuilib, dvsmonctl
        configure_cam('all')
        
        ...
        
        dvsmonctl.reset_LMC(cam.s0002)
        
        ...
        
        cat = dvsmonctl.tle_cat(cam) # Downloads to ~/tles.txt by default

    @author: aph@sarao.ac.za
'''
import katpoint, time
import numpy as np
import urllib.request


def ska_tango(ant, sub, cmd_args=None, attr_value=None):
    """ Either perform a command, or set an attribute value, on the SKA-MID Tango device.
        @param ant: control object for dish proxy (e.g. cam.s0001)
        @param sub: either 'dsh', 'dsm' or 'spfc'
        @param cmd_args: name of command, or (name, args...) for the command to execute, or None.
        @param attr_value: (name, value) for the attribute, or None
        @return: text representation of the output generated from the Tango
    """
    import subprocess
    results = None
    addr = "\"%s\"" % eval("ant.sensor.%s_tango_address.get_value()"%sub)
    tango_dp_instr = lambda dp_addr,instr: subprocess.check_output(["ssh","kat@10.97.8.2","python","-c","'import tango; dp=tango.DeviceProxy(%s); %s'"%(dp_addr,instr)], shell=False)
    if (cmd_args is not None):
        cmd_args = np.atleast_1d(cmd_args)
        cmd, args = cmd_args[0], cmd_args[1:]
        cmd_args = cmd + ("()" if (len(args) == 0) else "(%s)"%",".join([str(_) for _ in args]))
        if (cmd_args.lower() == "restartserver()"):
            addr = "tango.DeviceProxy(%s).adm_name()"%addr
        results = tango_dp_instr(addr, "dp."+cmd_args).strip()
    if (attr_value is not None):
        attr_value = np.atleast_1d(attr_value)
        set_value = "" if (len(attr_value) == 1) else "=%s"%attr_value[1]
        ret = tango_dp_instr(addr, "dp.%s%s; print(dp.%s)"%(attr_value[0],set_value,attr_value[0])).strip()
        results = ret if (results is None) else [results, ret]
    return results
# Either perform a command, or set an attribute value, on the SKA-MID dish-manager.
x_dsh = lambda ant, cmd_args=None, attr_value=None: ska_tango(ant, 'dsh', cmd_args, attr_value)
# Either perform a command, or set an attribute value, on the SKA-MID ds-manager.
x_dsm = lambda ant, cmd_args=None, attr_value=None: ska_tango(ant, 'dsm', cmd_args, attr_value)


def reset_ACU(cam_ant):
    """ Acknowledge interlocks on the ACU & actions not currently in CAM or LMC code. Necessary e.g. after ESTOP, manual control or OHB GUI /SCU work.
        This should be a temporary hack - follow up with CAM & LMC teams!
    """
    if (cam_ant.name[0] == 's'):
        ska_tango(cam_ant, 'dsm', cmd_args="InterlockAck")
        ska_tango(cam_ant, 'dsm', cmd_args="ResetAxesCommand")
        ska_tango(cam_ant, 'dsh', attr_value=("ignoreSpfrx",True))
        # The following are read-only
        if (ska_tango(cam_ant, 'dsm', attr_value="pointing_status_staticcorractive") == 'True') or (ska_tango(cam_ant, 'dsm', attr_value="pointing_status_ambtempcorractive") == 'True'):
            print("WARNING: ACU Static Pointing Model for current band is active, must be activated manually!")
        
        if (cam_ant.sensors.mode.get_value() == 'STOW'):
            ska_tango(cam_ant, 'dsm', cmd_args="UnStow")
    
    else:
        import tango
        dsm_addr = cam_ant.sensors.dsm_tango_address.get_value()
        dsm = tango.DeviceProxy(dsm_addr)
        
        # Defaults that are sometimes messed up after LMC testing
        dsm.utcTimeEnabled = True; dsm.mjdTimeDriftCorrEnabled = False
        dsm.interpolationMode = {'NEWTON':0, 'SPLINE':1}['SPLINE']
        
        # Try to clear interlocks & error states after site work has been completed 
        dsm.RequestAuthority(); time.sleep(1)
        dsm.AckInterlock(); time.sleep(5)
        dsm.ClearLatchedErrors(); time.sleep(1)
        
        # Inconsistent STOW state not handled properly by LMC at present 03/2026
        if ("STOWED" in dsm.elaxisstate.name and not "STOWED" in dsm.azaxisstate.name):
            dsm.Unstow(); time.sleep(20)
        
        if (set(dsm.pointingModelParams) != {0}):
            print("WARNING: ACU Static Pointing Model for current band is non-zero!")
        
    # "STOP" should get things "ready to operate", including "ResetDishMode" which:
    #  1. flushes the task queue
    #  2. resets al progress attributes (StandbyLPModeProgress, SetStowModeProgress, etc)
    cam_ant.req.mode("STOP")


def release_ACU_authority(cam_ant):
    """ Release control authority on the ACUs """
    import tango
    for ant in np.atleast_1d(cam_ant):
        if (cam_ant.name[0] == 's'):
            ska_tango(ant, 'dsm', cmd_args="ReleaseAuth")
        else:
            dsm_addr = ant.sensors.dsm_tango_address.get_value()
            dsm = tango.DeviceProxy(dsm_addr)
            dsm.ReleaseAuthority()


def spfc_clear_errors(cam_ant, band=2, go_fp=True):
    """ Attempt to clear error status for a specific feed.
        @param band: 1 | 2 | 3 | '5a' | '5b' (default 2)
        @param go_fp: True to transition to OPERATE-FP or False to leave it in MAINTENANCE (default True) """
    import tango
    for ant in np.atleast_1d(cam_ant):
        if (ant.name[0] == 's'):
            ska_tango(ant, 'spfc', ('SetFeedMode',[band,2])); time.sleep(5) # MAINTENANCE
            ska_tango(ant, 'spfc', ('SendFeedCommand',[band,0])); time.sleep(5) # 0=CLEAR-ERRORS, 1=REGENERATE (SKA-TEL-DSH-0000055 rev 3 is wrong)
            if go_fp:
                ska_tango(ant, 'spfc', ('SetFeedMode',[band,1])) # OPERATE
        elif (ant.name[0] == 'e'):
            spfc_addr = ant.sensors.spfc_tango_address.get_value()
            spfc = tango.DeviceProxy(spfc_addr)
            spfc.SetFeedMode([band,2]); time.sleep(5) # MAINTENANCE
            spfc.SendFeedCommand([band,0]); time.sleep(5) # 0=CLEAR-ERRORS, 1=REGENERATE (SKA-TEL-DSH-0000055 rev 3 is wrong)
            if go_fp:
                spfc.SetFeedMode([band,1]) # OPERATE


def set_LNAs(cam_ant, band=2, enable=True, also_tempctl=None, also_sb_digitizer=None):
    """ Toggle the Band's LNA's ON/OFF.
        @param band: 1 | 2 | 3 | '5a' | '5b' (default 2)
        @param also_tempctl: if True/False then also turn the temperature control system ON/OFF (default None)
        @param also_sb_digitizer: if True/False then also turn the MKE S-band digitiser ON/OFF (default None) """
    import tango
    lnaH, lnaV, pid = 'b%sLnaHPowerState'%band, 'b%sLnaVPowerState'%band, 'b%sLnaPidPowerState'%band
    amp2H, amp2V = 'b%sAmp2HPowerState'%band, 'b%sAmp2VPowerState'%band
    for ant in np.atleast_1d(cam_ant):
        if (ant.name[0] == 's'):
            if ('OPERATE' not in ska_tango(ant, 'spfc', attr_value='b%sOperatingState'%band)): # "OPERATE_FULL"
                print("ERROR: Band%s is not in OPERATE - you must call spfc_SetOperateMode() manually!"%band)
                continue
            
            current = [eval(ska_tango(ant, 'spfc', attr_value=r)) for r in [lnaH, lnaV, amp2H, amp2V]]
            print("INFO: Band%s amplifiers are currently"%band, current)
            if enable and not np.all(current):
                print(" --> turning them ON.")
                if not np.all(current[:2]):
                    ska_tango(ant, 'spfc', attr_value=(lnaH,True)); time.sleep(5); ska_tango(ant, 'spfc', attr_value=(lnaV,True))
                if not np.all(current[2:]):
                    ska_tango(ant, 'spfc', attr_value=(amp2H,True)); time.sleep(5); ska_tango(ant, 'spfc', attr_value=(amp2V,True))
            elif (not enable) and np.any(current):
                print(" --> turning them OFF.")
                if np.any(current[:2]):
                    ska_tango(ant, 'spfc', attr_value=(lnaH,False)); time.sleep(5); ska_tango(ant, 'spfc', attr_value=(lnaV,False))
                if np.any(current[2:]):
                    ska_tango(ant, 'spfc', attr_value=(amp2H,False)); time.sleep(5); ska_tango(ant, 'spfc', attr_value=(amp2V,False))
            if also_tempctl in (True, False):
                ret = ska_tango(ant, 'spfc', attr_value=(pid,False))
                if (ret != str(also_tempctl)): # 08/2026 attribute doesn't seem exposed by SKA-MID's 'dsh'
                    print("WARNING: Unable to turn %s temperature control for Band%s!"%('on' if also_tempctl else 'off', band))
        
        elif (ant.name[0] == 'e'):
            spfc_addr = ant.sensors.spfc_tango_address.get_value()
            spfc = tango.DeviceProxy(spfc_addr)
            
            op_unit = {'3':'345', '4':'345', '5a':'345', '5b':'345'}.get(str(band), band)
            if (spfc.read_attribute('b%sOperatingState'%op_unit).value != 3): # "OPERATE"
                print("ERROR: Band%s is not in OPERATE - you must call spfc_SetOperateMode() manually, to be safe!"%op_unit)
                continue
            
            current = [r.value for r in spfc.read_attributes([lnaH, lnaV, amp2H, amp2V])]
            print("INFO: Band%s amplifiers are currently"%band, current)
            if enable and not np.all(current):
                print(" --> turning them ON.")
                if not np.all(current[:2]):
                    spfc.write_attributes([(lnaH,True), (lnaV,True)])
                if not np.all(current[2:]):
                    spfc.write_attributes([(amp2H,True), (amp2V,True)])
            elif (not enable) and np.any(current):
                print(" --> turning them OFF.")
                if np.any(current[:2]):
                    spfc.write_attributes([(lnaH,False), (lnaV,False)])
                if np.any(current[2:]):
                    spfc.write_attributes([(amp2H,False), (amp2V,False)])
            if also_tempctl in (True, False):
                spfc.write_attribute(pid, also_tempctl)
            if also_sb_digitizer in (True, False):
                spf_sb = tango.DeviceProxy(spfc_addr[:-1] + '345')
                spf_sb.write_attribute('sbDigitizerPowerState', also_sb_digitizer)


def set_TiltCorrections(cam_ants, tiltcorr=True):
    """ Disable SPEM & Temperature corrections, and en/disable Tilt corrections on the specified dishes.
        This command is currently not exposed in enough detail by the CAM proxy, so use the tango interface directly.
        
        @param ants: list of instances of CAM Receptor/Dish Proxy.
        @param tiltcorr: enable/disable ACU's internal inclinometer-based corrections (default True)
    """
    import tango
    cam_ants = np.atleast_1d(cam_ants)
    for a in cam_ants:
        if (a.name[0] == 's'):
            x_dsm(a, attr_value=('tiltPointCorrEnabled', tiltcorr))
        elif (a.name[0] == 'e'):
            dsm = tango.DeviceProxy(a.sensor.dsm_tango_address.get_value())
            if hasattr(dsm, "tiltPointCorrEnabled"):
                dsm.tiltPointCorrEnabled = tiltcorr
            elif hasattr(dsm, "tiltOnInput"):
                dsm.tiltOnInput = tiltcorr
    
    # Wait once, for all changes, rather than waiting for changes for individual dishes
    if (len(cam_ants) > 0):
        time.sleep(3)


def check_defaults(cam_ant, reset=False):
    """ Report on critical default values for the specified dish
        @param reset: True to also set the minimum critical defaults (default False) """
    import tango
    lmc = tango.DeviceProxy(cam_ant.sensors.dsh_tango_address.get_value())
    dsm = tango.DeviceProxy(cam_ant.sensors.dsm_tango_address.get_value())
    spfc = tango.DeviceProxy(cam_ant.sensors.spfc_tango_address.get_value())
    
    def report_values(device, attr_name='mjdTimeDriftCorrEnabled'):
        """ Prints out "Read" & "Written" values for a device attribute. """
        try:
            log = ""
            for an in np.atleast_1d(attr_name):
                attr_val = device.read_attribute(an)
                log += "%s W:%s [R:%s]\t"%(an,attr_val.w_value,attr_val.value)
            print(log)
        except Exception as e:
            print("\nSkipping over error", e)
    
    report_values(lmc, attr_name=['versionId'])
    report_values(dsm, attr_name=['utcTimeEnabled','trackTableDynBufferingEnabled','trackTableBufferingEnabled','mjdTimeDriftCorrEnabled'])
    report_values(dsm, attr_name=['pointingModelParams'])
    report_values(dsm, attr_name=['staticPointCorrEnabled','tiltPointCorrEnabled','tempPointCorrEnabled'])
    report_values(dsm, attr_name=['interpolationMode'])
    report_values(spfc, attr_name=['b2DefaultStartState','b2OperatingState','b2LnaHPowerState','b2LnaVPowerState'])
        
    if reset: # Set only the critical default values for a dish that are not currently set by default LMC.
        dsm.utcTimeEnabled = True; dsm.mjdTimeDriftCorrEnabled = False; time.sleep(1) # Messed up by LMC startup and tests
        dsm.interpolationMode = {'NEWTON':0, 'SPLINE':1}['SPLINE']
        dsm.trackTableDynBufferingEnabled = True; dsm.trackTableBufferingEnabled = True # These are set-up correctly by LMC


def match_ku_siggen_freq(cam, override=False):
    """ The frequency of the Ku-band reference LO signal generator must be changed manually,
        the subarray's "x band" center frequency only updates sensors and metadata.
        See https://skaafrica.atlassian.net/browse/MKT-50 
    
        A change is only made if all active "x band" subarrays have the same center frequency.
    """
    active_subs = [sa for sa in [cam.subarray_1,cam.subarray_2,cam.subarray_3,cam.subarray_4] if (sa.sensors.state.get_value()=='active')]
    xband_subs = [sa for sa in active_subs if (sa.sensors.band.get_value()=='x')]
    xband_fc = [sa.sensors.requested_rx_centre_frequency.get_value() for sa in xband_subs]
    if (len(set(xband_fc)) == 1) or override:
        fc = xband_fc[0]
        fLO = (fc -  1712e6*3/4.) / 100. # Hz
        current_fLO = cam.anc.sensors.siggen_ku_frequency.get_value()
        if (abs(current_fLO-fLO) > 0.01):
            cam.anc.req.siggen_ku_frequency(fLO)
            print("INFO: UPDATED Ku reference LO from %g to %g" % (current_fLO, fLO))
    elif (len(set(xband_fc)) > 1):
        print("WARNING: MANUAL OVERRIDE REQUIRED. Multiple x band subarrays are active at present with different center frequencies.") 


def trk(pointables, tgt, tiltcorr=None):
    """ Track the specified target in a "manual control session"
        @param pointables: list of control objects e.g. [cam.ant1, cam.ant2, cam.cbf_1]
        @param tgt: target object or description e.g. cam.sources['3C 279']
        @param tiltcorr: True|False|None, with None to leave unchanged (default None)
    """
    pointables = np.atleast_1d(pointables)
    tgt = tgt if isinstance(tgt, str) else tgt.description
    for proxy in pointables:
        proxy.req.target(tgt)
    for proxy in pointables:
        if hasattr(proxy.req, 'mode'):
            proxy.req.mode("POINT")
    
    if (tiltcorr in [True,False]):
        import tango
        for proxy in pointables:
            if hasattr(proxy.req, 'dsm_DisablePointingCorrections'):# HACK for MKE Dishes as of 08/2025 not exposed via proxy 
                dsm = tango.DeviceProxy(proxy.sensors.dsm_tango_address.get_value())
                dsm.staticPointCorrEnabled = False
                dsm.tempPointCorrEnabled = False
                if tiltcorr:
                    # proxy.req.dsm_EnablePointingCorrections()
                    dsm.tiltPointCorrEnabled = True
                else:
                    # proxy.req.dsm_DisablePointingCorrections()
                    dsm.tiltPointCorrEnabled = False
     

def tle_cat(cam, tags="geo,intelsat", savefn="~/tles.txt"):
    """ Download the current CelesTrak TLEs and combine it into one catalogue file.
        Then instantiates a katpoint catalogue from this file, using the current session's reference antenna.
        
        @param tags: the TLE groups to download as comma-separated list (default "geo,intelsat").
        @param savefn: the name of the file that will contain the downloaded TLEs (all concatenated in sequence)
        @return: the katpoint.Catalogue 
    """
    groups = tags.split(",")
    urllib.request.urlretrieve("https://celestrak.org/NORAD/elements/gp.php?GROUP=%s&FORMAT=tle"%groups[0], savefn)
    for group in groups[1:]:
        urllib.request.urlretrieve("https://celestrak.org/NORAD/elements/gp.php?GROUP=%s&FORMAT=tle"%group, "/tmp/tle.txt")
        with open(savefn,"at") as geos:
            with open("/tmp/tle.txt", "rt") as temp:
                geos.writelines([line for line in temp])
    
    cat = katpoint.Catalogue(add_specials=False, antenna=cam.sources.antenna)
    cat.add_tle(open(savefn))
    return cat

geo_cat = tle_cat # Alias
