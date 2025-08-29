
from scipy.optimize import least_squares
import numpy as np
import pylab as pl

def sortkey(x):
    return x.split('-')[0][:4]

def calibObj(Ab,x,y,z):
    #A = np.array([[Ab[0],Ab[3], Ab[4]],[0, Ab[1],Ab[5]],[ 0, 0, Ab[2]]])
    #B = Ab[6:]*np.ones((1,3))
    A,B = getMatrices(Ab)
    data = np.array([x,y,z])
    x = np.dot(A,data) + np.tile(B,(len(x),1)).T - (data/np.tile(np.linalg.norm(data,axis=0),(3,1)))
    return np.linalg.norm(x,axis=0)

def getMatrices(Ab):
    A = np.array([[Ab[0],Ab[3], Ab[4]],[0, Ab[1],Ab[5]],[ 0, 0, Ab[2]]])
    B = Ab[6:]*np.ones((1,3))
    return A,B

def evaluate(A,B,data):
    return (np.dot(A,data) + np.tile(B,(np.shape(data)[1],1)).T).T

def calibrate(data):#,inds):
    Ab = np.array([1,1,1,0,0,0,0,0,0])
    Aupdate = np.diag((1,1,1))
    Bupdate = np.array([0,0,0])*np.ones((1,3))
    #d = data[inds,:]

    oldObj = 1
    newObj = 0
    maxIts = 1000
    its = 0

    while (abs(oldObj - newObj)>1e-5 and its < maxIts):
        result = least_squares(calibObj,Ab,args = data,verbose=0)
        Ab = result.x
        oldObj = newObj
        newObj = result.cost
        A,B = getMatrices(Ab)
        data = evaluate(A,B,data).T

        Aupdate = np.dot(A,Aupdate)
        Bupdate = np.dot(A,Bupdate.T).T+B

        its+=1

    print(its,np.linalg.norm(evaluate(Aupdate,Bupdate,data)),newObj)
    return Aupdate, Bupdate #, evaluate(Aupdate,Bupdate,data.T) #(np.dot(Aupdate,data.T) + np.tile(Bupdate,(np.shape(data)[0],1)).T).T
    #return Aupdate,Bupdate

def angleObj(x,theta,phi,mag,xyz):
    F = np.zeros((3,))
    F[0] = np.cos(theta)*np.cos(x)*mag[0] + (np.sin(theta)*np.sin(phi)*np.cos(x) - np.sin(x)*np.cos(phi))*mag[1] + (np.sin(theta)*np.cos(phi)*np.cos(x) + np.sin(phi)*np.sin(x))*mag[2] - xyz[0]
    F[1] = np.cos(theta)*np.sin(x)*mag[0] + (np.sin(theta)*np.sin(phi)*np.sin(x) + np.cos(x)*np.cos(phi))*mag[1] + (np.sin(theta)*np.cos(phi)*np.sin(x) - np.sin(phi)*np.cos(x))*mag[2] - xyz[1]
    F[2] = -np.sin(theta)*mag[0] + np.cos(theta)*np.sin(phi)*mag[1] + np.cos(theta)*np.cos(phi)*mag[2] - xyz[2]
    return F

def rotation(Euler,Eend):
    # Detect changes in angle
    angle = np.zeros(np.shape(Euler)[1])
    direction = np.zeros((np.shape(Euler)[1],3))

    diff = Euler - Eend
    inds2 = np.where((diff.T == (0,0,0)).all(axis=1))
    inds2 = np.unique(inds2[0])

    # Rotation occurred
    inds = np.where((diff.T != (0,0,0)).all(axis=1))
    inds = np.unique(inds[0])

    # No rotation
    #mask = np.ones(len(diff), np.bool)
    #mask[inds] = 0
    direction[inds2] = [1,0,0]

    #inds = np.isin(np.arange(len(diff)),inds,assume_unique=True)

    #Roll Pitch Yaw
    cR = np.cos(Euler[0,:])
    cP = np.cos(Euler[1,:])
    cY = np.cos(Euler[2,:])
    sR = np.sin(Euler[0,:])
    sP = np.sin(Euler[1,:])
    sY = np.sin(Euler[2,:])
    R1 = np.array([[cY*cP, -cR*sY + sR*sP*cY, sR*sY + cR*sP*cY],
                [cP*sY, cR*cY + sR*sP*sY, -sR*cY + cR*sP*sY], 
                [-sP, sR*cP, cR*cP]])
    
    cR = np.cos(Eend[0,:])
    cP = np.cos(Eend[1,:])
    cY = np.cos(Eend[2,:])
    sR = np.sin(Eend[0,:])
    sP = np.sin(Eend[1,:])
    sY = np.sin(Eend[2,:])
    R2 = np.array([[cY*cP, -cR*sY + sR*sP*cY, sR*sY + cR*sP*cY],
               [cP*sY, cR*cY + sR*sP*sY, -sR*cY + cR*sP*sY], 
               [-sP, sR*cP, cR*cP]])

    Rinc = np.linalg.solve(R2.T, R1.T).T 
    angle[inds] = np.arccos(0.5*(np.trace(Rinc[:,:,inds])-1))

    # These give a unit vector in body coordinates, so 0 is the flat plane (which should be 0)
    # and the other two are from vertical and from N
    direction[inds,0] = (Rinc[2,1,inds] - Rinc[1,2,inds])/(2*np.sin(angle[inds]))
    direction[inds,1] = (Rinc[0,2,inds] - Rinc[2,0,inds])/(2*np.sin(angle[inds]))
    direction[inds,2] = (Rinc[1,0,inds] - Rinc[0,1,inds])/(2*np.sin(angle[inds]))
    return angle, direction

def smooth(points,window_width=61):

    # Hamming window
    window = 0.54 - 0.46*np.cos(2*np.pi*np.arange(window_width)/window_width)
    window /= np.sum(window)

    return np.convolve(points,window,'same')

def plot_wBounds(curve,sigma,filename):
    pl.ion()
    pl.figure()
    curve = smooth(curve)
    sigma = smooth(sigma)
    x = np.arange(len(curve))
    pl.fill_between(x,curve-3*np.sqrt(sigma),curve+3*np.sqrt(sigma))
    pl.plot(x,curve)
    pl.savefig(filename)

