# Read data from egg loggers with accelerometer and magnetometer
# Convert into Euler angles, detect rotations
# Stephen Marsland, February 2025

# Assumes that the long egg axis is x
#mat = scipy.io.loadmat('file.mat')
# can use input() to get entries from command line

import numpy as np
import pylab as pl
import helper_funcs
import glob, time
from pathlib import Path
from scipy.optimize import least_squares
#import time

def analyse_all(topDir):
    loggerDirs = [x for x in Path(topDir).iterdir() if x.is_dir()]
    for l in loggerDirs:
        print(l)
        start = time.time()
        processLogger(l)
        print(time.time()-start)

def load_files(loggerDir,ntemps=1):
    data = np.empty((1,16))
    for filename in sorted(loggerDir.glob('*')):
        if 'CONFIG' not in str(filename):
            with open(filename, 'rb') as fid:
                leng = len(data)
                data = np.append(data,np.fromfile(fid, np.int16).reshape((-1, 16)),axis=0)

    # We only use the first 8 values (and first row is blank)
    # TODO -- other temperatures, would be first 10 values
    if ntemps==1:
        keep=8
    else:
        keep=10
    data = data[1:,:keep]
    npoints = np.shape(data)[0]
    data[:,0] = np.arange(npoints)
    data = data.astype(float)
    return data

def processLogger(loggerDir):

    # Files are 3600 lines, which is 1 hour at 1 per second
    ntemps=1
    st = time.time()
    data = load_files(loggerDir,ntemps)
    npoints = np.shape(data)[0]
    print("Data loaded",npoints)
    # The data we have are:
    # index, acc1, acc2, acc3, mag1, mag2, mag3, temp1, (temp2, temp3)

    # (1) Calibrate
        # (a) Temperature for on-board sensor (from Matlab code)
    data[:,-ntemps:] = 25+data[:,-ntemps:]/128
    
        # (b) Accelerometer and Magnetometer
        # (i) get 500 random datapoints from middle 80\% without outliers
    inds = np.where((np.linalg.norm(data[npoints//10:-npoints//10,1:4:],axis=1)<1.025*2**(14)) & (np.linalg.norm(data[npoints//10:-npoints//10,1:4],axis=1)>0.975*2**(14)) ) 
    inds = np.squeeze(inds)
    inds += np.ones(np.shape(inds),dtype=int)*npoints//10
    np.random.shuffle(inds)
    inds = inds[:min(500,len(inds))]

        # (ii) find rotation, translation matrices and apply
    AAcc,BAcc = helper_funcs.calibrate(data[inds,1:4].T)
    meanMag=np.mean(data[inds,4:7],axis=0)
    newMags = data[inds,4:7] - meanMag
    AMag,BMag = helper_funcs.calibrate(newMags.T)
    data[:,1:4] = helper_funcs.evaluate(AAcc,BAcc,data[:,1:4].T)
    data[:,4:7] = helper_funcs.evaluate(AMag,BMag,(data[:,4:7]-meanMag).T)
    
    AccMean = np.mean(np.linalg.norm(data[:,1:4],axis=1))
    AccStd = np.std(np.linalg.norm(data[:,1:4],axis=1))
    MagMean = np.mean(np.linalg.norm(data[:,4:7],axis=1))
    MagStd = np.std(np.linalg.norm(data[:,4:7],axis=1))
    
        # (iii) Normalise
    data[:,1:4] /= np.tile(np.linalg.norm(data[:,1:4],axis=1),(3,1)).T
    data[:,4:7] /= np.tile(np.linalg.norm(data[:,4:7],axis=1),(3,1)).T
        
        # (iv) Magnetic field strength
    z = np.mean(np.sum(data[inds,1:4]*data[inds,4:7],axis=1))
    xyz = np.array([0,np.sqrt(1-z*z),-z])
    
        # (v) Smooth data
    window_width=21
    window = 0.54 - 0.46 * np.cos(2*np.pi*np.arange(window_width)/(window_width-1))
    window = window / np.sum(window);
    for i in range(1,7):
        data[:,i] = np.convolve(data[:,i],window,'same')
    
    print("Data calibrated and normalised")

        # (vi) Kalman Filter
        # (vi1a) Initial state
    theta0 = np.arcsin(-data[0,1]/np.linalg.norm(data[0,1:4]))
    phi0 = np.arcsin(data[0,2]/np.linalg.norm(data[0,1:4])/np.cos(theta0))
    psi0 = least_squares(helper_funcs.angleObj,0,bounds=(-2*np.pi,2*np.pi),args=(theta0,phi0,data[0,4:7],xyz))
    psi0 = psi0.x[0]

        # (vi1b) Quaternions (order: yaw (psi), pitch (theta), roll (phi))
    q = np.zeros((3,4))
    q[0,:] = [np.cos(psi0/2),0,0,np.sin(psi0/2)] 
    q[1,:] = [np.cos(theta0/2),0,np.sin(theta0/2),0]
    q[2,:] = [np.cos(phi0/2),np.sin(phi0/2),0,0]

    q01 = [q[0,0]*q[1,0] - q[0,1]*q[1,1] - q[0,2]*q[1,2] - q[0,3]*q[1,3],
        q[0,1]*q[1,0] + q[0,0]*q[1,1] + q[0,3]*q[1,2] - q[0,2]*q[1,3],
        q[0,2]*q[1,0] - q[0,3]*q[1,1] + q[0,0]*q[1,2] + q[0,1]*q[1,3],
        q[0,3]*q[1,0] + q[0,2]*q[1,1] - q[0,1]*q[1,2] + q[0,0]*q[1,3]]

    mu =  [q[2,0]*q01[0] - q[2,1]*q01[1] - q[2,2]*q01[2] - q[2,3]*q01[3],
        q[2,0]*q01[1] + q[2,1]*q01[0] + q[2,2]*q01[3] - q[2,3]*q01[2],
        q[2,0]*q01[2] - q[2,1]*q01[3] + q[2,2]*q01[0] + q[2,3]*q01[1],
        q[2,0]*q01[3] + q[2,1]*q01[2] - q[2,2]*q01[1] + q[2,3]*q01[0]]

        # (vi1c) Noise processes
    Sigma = np.diag((0.1**2,0.1**2,0.1**2,0.1**2))
    Rt = np.diag((0.1**2,0.1**2,0.1**2,0.1**2))
    Qt = np.diag((AccStd**2,AccStd**2,AccStd**2,MagStd**2,MagStd**2,MagStd**2))

    print("Kalman Filter initialised")

        # (vi2) Kalman Filter updates
    Euler = np.zeros((3,len(data)))
    EulerSigma = np.zeros((3,len(data)))
    counter = 0
    J = np.zeros((6,4))
    while counter < len(data):
        #if np.mod(counter,3600)==0:
            #print("Hour ",counter//3600+1," of ",np.shape(data)[0]//3600+1)
        Sigma += Rt
        # Check if accelerometer \approx 1G 
        if np.abs(1-np.sqrt(np.sum(data[counter,1:4]**2))) < 0.025:

            # If so, compute accelerations and magnetic field
            T = np.array([[1-2*mu[2]*mu[2]-2*mu[3]*mu[3], 2*mu[1]*mu[2]-2*mu[0]*mu[3], 2*mu[1]*mu[3]+2*mu[0]*mu[2]],
                    [2*mu[1]*mu[2]+2*mu[0]*mu[3], 1-2*mu[1]*mu[1]-2*mu[3]*mu[3], 2*mu[2]*mu[3]-2*mu[0]*mu[1]],
                    [2*mu[1]*mu[3]-2*mu[0]*mu[2], 2*mu[2]*mu[3]+2*mu[0]*mu[1], 1-2*mu[1]*mu[1]-2*mu[2]*mu[2]]])
            predAcc = np.dot(T.T,np.array([[0],[0],[-1]])).T
            predMag = np.dot(T.T,xyz)

            # Compute Jacobian
            J[0,:] = [2*mu[2],-2*mu[3],2*mu[0],-2*mu[1]]
            J[1,:] = [-2*mu[1],-2*mu[0],-2*mu[3],-2*mu[2]]
            J[2,:] = [0,4*mu[1],4*mu[2],0]
            J[3,:] = [2*mu[3]*xyz[1]-2*mu[2]*xyz[2], 2*mu[2]*xyz[1]+2*mu[3]*xyz[2],-4*mu[2]*xyz[0]+2*mu[1]*xyz[1]-2*mu[0]*xyz[2],-4*mu[3]*xyz[0]+2*mu[0]*xyz[1]+2*mu[1]*xyz[2]]
            J[4,:] = [-2*mu[3]*xyz[0]+2*mu[1]*xyz[2], 2*mu[2]*xyz[0]-4*mu[1]*xyz[1]+2*mu[0]*xyz[2],2*mu[1]*xyz[0]+2*mu[3]*xyz[2],-2*mu[0]*xyz[0]-4*mu[3]*xyz[1]+2*mu[2]*xyz[2]]
            J[5,:] = [2*mu[2]*xyz[0]-2*mu[1]*xyz[1], 2*mu[3]*xyz[0]-2*mu[0]*xyz[1]-4*mu[1]*xyz[2],2*mu[0]*xyz[0]+2*mu[3]*xyz[1]-4*mu[2]*xyz[2],2*mu[1]*xyz[0]+2*mu[2]*xyz[1]]
        
            # Compute Kalman Gain
            B = np.dot(Sigma,J.T)
            A = np.dot(J,B)+Qt
            K = np.linalg.solve(A.T, B.T).T

            # Update
            error = np.hstack((np.squeeze(data[counter,1:4]-predAcc),data[counter,4:7]-predMag))
            mu += np.dot(K,error)
            mu /= np.sqrt(np.sum(mu*mu))
            Sigma = np.dot((np.eye(4) - np.dot(K,J)),Sigma)

        # (vi3) Euler angles
        Euler[0,counter] = np.arctan2(2*(mu[2]*mu[3] + mu[0]*mu[1]),1-2*(mu[1]*mu[1] + mu[2]*mu[2])) # Roll
        Euler[1,counter] = np.arcsin(-2*(mu[1]*mu[3] - mu[0]*mu[2])) # Pitch
        Euler[2,counter] = np.arctan2(2*(mu[1]*mu[2] + mu[0]*mu[3]),1-2*(mu[2]*mu[2]+mu[3]*mu[3])) # Yaw

        # (vi4) Derivatives
        dEuler = np.zeros((3,4))
        divisor1 = (1-2*mu[1]*mu[1]-2*mu[2]*mu[2])
        dEuler[0,:] = [ 2*mu[1] / divisor1 / (1+(2*mu[2]*mu[3]+2*mu[0]*mu[1])**2/divisor1**2),
                        (2*mu[0] / divisor1 + 4*(2*mu[2]*mu[3]+2*mu[0]*mu[1]) / divisor1**2*mu[1])/(1+(2*mu[2]*mu[3]+2*mu[0]*mu[1])**2/divisor1**2),
                        (2*mu[3] / divisor1 + 4*(2*mu[2]*mu[3]+2*mu[0]*mu[1]) / divisor1**2*mu[2])/(1+(2*mu[2]*mu[3]+2*mu[0]*mu[1])**2/divisor1**2),
                        2*mu[2] / divisor1 / (1+(2*mu[2]*mu[3]+2*mu[0]*mu[1])**2/divisor1**2)]
        divisor = np.sqrt(1-4*mu[1]*mu[1]*mu[3]*mu[3] + 8*mu[1]*mu[3]*mu[0]*mu[2] - 4*mu[0]*mu[0]*mu[2]*mu[2])
        dEuler[1,:] = [ 2*mu[2] / divisor, -2*mu[3] / divisor, 2*mu[0] / divisor, -2*mu[1] / divisor]
        divisor1 = (1-2*mu[2]*mu[2]-2*mu[3]*mu[3])
        divisor2 = (1+(2*mu[1]*mu[2]+2*mu[0]*mu[3])**2/(1-2*mu[2]*mu[2]-2*mu[3]*mu[3])**2)
        mult = 4*(2*mu[1]*mu[2]+ 2*mu[0]*mu[3])
        dEuler[2,:] = [ 2*mu[3] / divisor1 / divisor2,
                        2*mu[2] / divisor1 / divisor2,
                        (2*mu[1] / divisor1 + mult / divisor1**2*mu[2])/divisor2,
                        (2*mu[0] / divisor1 + mult / divisor1**2*mu[3])/divisor2]

        EulerSigma[0,counter] = np.sum(dEuler[0,:]*dEuler[0,:]*np.diag(Sigma)) + 2*dEuler[0,:][0]*dEuler[0,:][1]*Sigma[0,1] + 2*dEuler[0,:][0]*dEuler[0,:][2]*Sigma[0,2] + 2*dEuler[0,:][0]*dEuler[0,:][3]*Sigma[0,3] + 2*dEuler[0,:][1]*dEuler[0,:][2]*Sigma[1,2] + 2*dEuler[0,:][1]*dEuler[0,:][3]*Sigma[1,3] + 2*dEuler[0,:][2]*dEuler[0,:][3]*Sigma[2,3]
        EulerSigma[1,counter] = np.sum(dEuler[1,:]*dEuler[1,:]*np.diag(Sigma)) + 2*dEuler[1,:][0]*dEuler[1,:][1]*Sigma[0,1] + 2*dEuler[1,:][0]*dEuler[1,:][2]*Sigma[0,2] + 2*dEuler[1,:][0]*dEuler[1,:][3]*Sigma[0,3] + 2*dEuler[1,:][1]*dEuler[1,:][2]*Sigma[1,2] + 2*dEuler[1,:][1]*dEuler[1,:][3]*Sigma[1,3] + 2*dEuler[1,:][2]*dEuler[1,:][3]*Sigma[2,3]
        EulerSigma[2,counter] = np.sum(dEuler[2,:]*dEuler[2,:]*np.diag(Sigma)) + 2*dEuler[2,:][0]*dEuler[2,:][1]*Sigma[0,1] + 2*dEuler[2,:][0]*dEuler[2,:][2]*Sigma[0,2] + 2*dEuler[2,:][0]*dEuler[2,:][3]*Sigma[0,3] + 2*dEuler[2,:][1]*dEuler[2,:][2]*Sigma[1,2] + 2*dEuler[2,:][1]*dEuler[2,:][3]*Sigma[1,3] + 2*dEuler[2,:][2]*dEuler[2,:][3]*Sigma[2,3]
        counter += 1
    
    print("Kalman Filter complete")
    
    Edelay = np.roll(Euler,-1,axis=1)
    angle, direction = helper_funcs.rotation(Euler,Edelay)
    print("Rotations found")
    
    # Smooth
    window_width = 61 # Wide window
    # Hamming window
    window = 0.54 - 0.46*np.cos(2*np.pi*np.arange(window_width)/window_width)
    window /= np.sum(window)
    angle_smooth = np.convolve(angle,window,'same')
    
    # Find significant changes
    threshold = 1e-3
    inds = np.squeeze(np.where(angle_smooth>threshold))
    timesBetween = np.squeeze(np.diff(inds))
    endStartTime = np.squeeze(np.where(timesBetween>1))
    startInd = inds[endStartTime[:-1]+1]-1
    endInd = inds[endStartTime[1:]]+1
    temps = data[inds,-ntemps:]
    
    angleChange,ax = helper_funcs.rotation(Euler[:,startInd],Euler[:,endInd])
    ax = np.where(ax<0.1,0,ax)
    # Delete those with no axis, or where axis is 1st (this case should do both)
    #which = np.where(np.sum(ax,axis=1)==0)
    which = np.where(np.argmax(ax,axis=1)==0)
    ax = np.delete(ax,which,axis=0)
    angleChange = np.delete(angleChange,which,axis=0)
    startInd = np.delete(startInd,which,axis=0)
    endInd = np.delete(endInd,which,axis=0)

    #inds2 = np.where(angleChange>10*np.pi/180)
    #angleChange = angleChange[inds2]
    #startTimes = startInd[inds2]
    #endTimes = endInd[inds2]
    print("End")

    l = loggerDir.parts
    topdir = ''.join(l[:-1])
    filestem = l[-1]
    np.savez(Path(topdir,filestem+'_processed.npz'),Euler,EulerSigma, angle,angle_smooth,startInd,endInd,angleChange,ax,data[:,-ntemps:])
    np.savetxt(Path(topdir,filestem+'_turns.csv'),np.vstack([angleChange,ax.T,startInd,endInd,temps]).T)
    
    #helper_funcs.plot_wBounds(Euler[0,:],EulerSigma[0,:],'roll.png')
    #helper_funcs.plot_wBounds(np.linalg.norm(Euler,axis=0),np.linalg.norm(EulerSigma,axis=0),'average.png')
    
    fig, (ax1, ax2) = pl.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.05)  # adjust space between Axes
    fig.title(filestem)

    if ntemps==1:
        ax1.plot(data[:,-1])
    else:
        for i in range(ntemps):
            ax1.plot(data[:,-i])
    #ax1.plot(data[:,-1])
    ax2.plot(np.linalg.norm(Euler,axis=0))
    ax2.plot(startInd,4*np.ones((len(startInd),1)),'g*')
    ax2.plot(endInd,4.5*np.ones((len(endInd),1)),'ro')
    which = np.where(np.argmax(ax,axis=1)==1)
    ax2.plot([startInd[which],endInd[which]],[4,4.5],'b')
    which = np.where(np.argmax(ax,axis=1)==2)
    ax2.plot([startInd[which],endInd[which]],[4,4.5],'m')
    pl.savefig(Path(topdir,filestem+'_rotation_events.png'))

    ax1.set_ylim(np.min(data[:,-1])-1, np.max(data[:,-1])+1)  
    ax2.set_ylim(0, 5)  

    ax1.spines.bottom.set_visible(False)
    ax2.spines.top.set_visible(False)
    ax1.xaxis.tick_top()
    ax1.tick_params(labeltop=False)  
    ax2.xaxis.tick_bottom()
    pl.savefig(Path(topdir,filestem+'_rotation_events.png'))

    #pl.figure()
    #pl.title(filestem)
    #pl.plot(np.linalg.norm(Euler,axis=0))
    #pl.plot(startInd,4*np.ones((len(startInd),1)),'g*')
    #pl.plot(endInd,4.5*np.ones((len(endInd),1)),'ro')
    #which = np.where(np.argmax(ax,axis=1)==1)
    #pl.plot([startInd[which],endInd[which]],[4,4.5],'b')
    #which = np.where(np.argmax(ax,axis=1)==2)
    #pl.plot([startInd[which],endInd[which]],[4,4.5],'m')
    #if ntemps==1:
        #pl.plot(temps)
    #else:
        #for i in range(ntemps):
            #pl.plot(temps[i,:])
    #pl.savefig(Path(topdir,filestem+'_rotation_events.png'))
    
def plot_matlab(results_dir):
    from scipy.io import loadmat
    results_dir = Path(results_dir)
    for filename in sorted(results_dir.glob('*RESULTS.mat')):
        print(filename)
        l = filename.parts
        topdir = ''.join(l[:-1])
        filestem = l[-1].split('.')[0]
        mat = loadmat(filename)
        mat = mat['newMat'][0][0]
        # There are 6 things: Results, angleDiff, angleDiffSmooth, endStartTime, [startInd,EndInd], deltaAngle 
        # And Results is: [time(1:end-1,1),Roll,Pitch,Yaw,RollSigma,PitchSigma,YawSigma, temp1(1:end-1,1),temp2(1:end-1,1),temp3(1:end-1,1)]

        pl.figure()
        pl.title(filestem)
        pl.plot(np.linalg.norm(mat[0][:,1:4],axis=1))
        pl.plot(mat[4][:,0],4*np.ones((len(mat[4]),1)),'g*')
        pl.plot(mat[4][:,1],4.5*np.ones((len(mat[4]),1)),'ro')
        pl.plot([mat[4][:,0],mat[4][:,1]],[4,4.5],'b')
        pl.savefig(Path(topdir,filestem+'_matlab_rotation_events.png'))
    

#processLogger('Juan_July2025/2_202')
#processLogger('Juan_July2025/1_201')
#import time
#start = time.time()
#a,d =processLogger('Test2/')
#print(time.time()-start)
#processLogger('Juan_July2025/3_206')
#processLogger('Juan_July2025/4_207')
#processLogger('Juan_July2025/5_208')
#processLogger('Juan_July2025/6_209')
#processLogger('Juan_July2025/7_210')

#np.vstack([data['arr_4'],data['arr_5']]).T

