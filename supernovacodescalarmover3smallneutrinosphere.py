#!/usr/bin/python

#This script speeds up the integration by making emissivityintegrandaftercos and emissivitynormalizationaftercos functions of Efermie and temperature instead of r. This then needs to be changed wherever these functions are called

# command line arguments are log10 of individual couplings and dark matter mass in MeV. For example, logcoupling=-2 means that g_nu = g_chi = 10^-2, and g_nu * g_chi = 10^-4

import scipy
from scipy.integrate import trapezoid
import mpmath
import numpy as np
import sys
from scipy.interpolate import RegularGridInterpolator

logcoupling = float(sys.argv[1])
#logdmmass = float(sys.argv[2])
#dmmass = 10**logdmmass
#dmmass=0.1#MeV mass
#mediatormass = float(sys.argv[2])
dmmass=float(sys.argv[2])
mediatormass = dmmass*3

trapping = 1
if trapping == 0:
    print("Trapping is turned off")
elif trapping == 1:
    print("Trapping is turned on")
else:
    print("Error: Invalid trapping value")

##### Constants #####

nAv=6.022*10**23
MeV = 1.0
erg = 624151.0
femtometer = 10**-13
km = 10**5
hbarc = 197*MeV*femtometer
c = 3*10**10
erg = 624151

G=6.674*10**(-8)

ecut=1500

##### Reading Supernova Simulation Data #####

file=open("../profiles/hydro-SFHo-s20.0-T=0.99983032.txt")
lines=file.readlines()
file.close()
simdata=[ [] for _ in range(25) ]
for line in lines[3:]:
    cols = str(line).split()
    if '#' in cols:
        cols.remove('#')
    for i in range(25):
        simdata[i].append(cols[i])

def temp(r):
    x=[float(a) for a in simdata[0][2:]]
    y=[float(b) for b in simdata[4][2:]]
    if r>x[-1]:
        return 0
    else:
        return(scipy.interpolate.CubicSpline(x,y)(r))

def nnunonnormalized(r):
    x=[float(aa) for aa in simdata[0][2:]]
    y=[nAv*float(bb) for bb in simdata[2][2:]]
    if r>x[-1]:
        return 0
    else:
        return(scipy.interpolate.CubicSpline(x,y)(r))

def massdensity(r):
    x=[float(a) for a in simdata[0][2:]]
    y=[float(b) for b in simdata[2][2:]]
    return(scipy.interpolate.CubicSpline(x,y)(r))
def massenclosedintegrand(r):
    return massdensity(r)*4*np.pi*r**2
def massenclosed(r):
    return scipy.integrate.quad(massenclosedintegrand,0,r)[0]

Rc = 10*km
Rnu = 22*km#39.8*km

##### Fermi Dirac Distribution and Neutrino Densities #####

def densityofstates(E):
    return E**2
def fermidirac(E,T,Efermi):
    return 1/(np.exp((E-Efermi)/T) + 1)
def fermidiractimesdos(E,T,Efermi):
    return densityofstates(E)/(np.exp((E-Efermi)/T) + 1)/(-2*T**3*mpmath.polylog(3,-np.exp(Efermi/T)))

def Efermie(r):
    x=[float(a) for a in simdata[0][2:]]
    y=[float(b) for b in simdata[8][2:]]
    return(scipy.interpolate.CubicSpline(x,y)(r))

def Efermiebar(r):
    return(-Efermie(r))

#using analytic integral
def nnueintegral(r):
    b=10*max(temp(r),Efermie(r))
    x0 = Efermie(r)
    t = temp(r)
    integral = t*(-b**2 * np.log(1 + np.exp((-b + x0)/t)) + 2*t*(b*mpmath.polylog(2,-np.exp((-b+x0)/t)) + t*(-mpmath.polylog(3,-np.exp(x0/t)) + mpmath.polylog(3,-np.exp((-b+x0)/t)))) )
    return 1/(2*np.pi**2)/(hbarc**3)*integral
def nnuebarintegral(r):
    b=10*max(temp(r),Efermie(r))
    x0 = -Efermie(r)
    t = temp(r)
    integral = t*(-b**2 * np.log(1 + np.exp((-b + x0)/t)) + 2*t*(b*mpmath.polylog(2,-np.exp((-b+x0)/t)) + t*(-mpmath.polylog(3,-np.exp(x0/t)) + mpmath.polylog(3,-np.exp((-b+x0)/t)))) )
    return 1/(2*np.pi**2)/(hbarc**3)*integral
def nnuxintegral(r):
    b=10*temp(r)
    x0 = 0
    t = temp(r)
    integral = t*(-b**2 * np.log(1 + np.exp((-b + x0)/t)) + 2*t*(b*mpmath.polylog(2,-np.exp((-b+x0)/t)) + t*(-mpmath.polylog(3,-np.exp(x0/t)) + mpmath.polylog(3,-np.exp((-b+x0)/t)))) )
    return 1/(2*np.pi**2)/(hbarc**3)*integral

print("NUMBER DENSITIES")
print("nue density testing integral is "+str(nnueintegral(8*km)))
print("nuebar density is "+str(nnuebarintegral(8*km)))
print("nux density is "+str(nnuxintegral(8*km)))

##### Dark Matter Production Rate #####

#####

array=[]
with open('tablecosineintegralMar18.txt','r') as infile:
    for line in infile:
        array.append([el.split(", ") for el in line.split("\t")])

masslist=[1,1.78,3.16,4,5,5.62,7.5,10,14,17.8,20,25,31.6,40,50,56.2,75,100,140,178,200,225,250,275,300,316,325,350,400,450,500,562,600,1000,1500,2000]
floatarray = [[float(a.replace("\n","").replace("*10**","e").replace("{","").replace("}","").replace("*^","e")) for a in b] for b in np.array(np.array(array)[:,:,masslist.index(dmmass)])]

x=np.arange(-3,3+0.02,0.02)
y=np.arange(-3,3+0.02,0.02)
gridinterp=RegularGridInterpolator((x,y),floatarray,fill_value=0,bounds_error=False)

#####

# This function is model-dependent #
def cosintegral(E1,E2,mdm,mmed,gnuchi):
    out = gridinterp([np.log10(E1),np.log10(E2)])
#    print(out)
    return out

# This function is model-dependent #
def emissivityintegrandaftercos(E1,E2,mdm,gnuchi,mmed,Efermie,t):
    if 4*E1*E2<=4*mdm**2:
        return 0
    else:
        return cosintegral(E1,E2,mdm,mmed,gnuchi)*(1/(8*np.pi**4)) * E1**2 * E2**2 * (fermidirac(E1,t,1.0*Efermie)*fermidirac(E2,t,-1.0*Efermie) + 2 * fermidirac(E1,t,0)*fermidirac(E2,t,0)) * (E1+E2) * c * gnuchi**4/hbarc**4

def emissivityaftercos(mdm,gnuchi,mmed,r):
    me=massenclosed(r)
    #print("emissivity")
    return scipy.integrate.dblquad(emissivityintegrandaftercos,0,ecut,lambda en: min(max(0,2*mdm/np.sqrt(1 - 2*G*me/(r*c**2))-en),ecut),ecut,args=(mdm,gnuchi,mmed,Efermie(r),temp(r)))[0]

# This function is model-dependent #
def emissivitynormalizationaftercos(E1,E2,mdm,gnuchi,mmed,Efermie,t):
    if 4*E1*E2<=4*mdm**2:
        return 0
    else:
        return cosintegral(E1,E2,mdm,mmed,gnuchi)*(1/(8*np.pi**4)) * E1**2 * E2**2 * (fermidirac(E1,t,1.0*Efermie)*fermidirac(E2,t,-1.0*Efermie) + 2 * fermidirac(E1,t,0)*fermidirac(E2,t,0)) * c * gnuchi**4 /hbarc**4

##### Scattering With Neutrinos #####

def beta(Edm,Mdm):
    return np.sqrt(Edm**2 - Mdm**2)/Edm
def cmvsquared(edm,enu,mdm,costh):
    pdm = np.sqrt(edm**2 - mdm**2)
    return (enu**2 + pdm**2 + 2*pdm*enu*costh)/(enu+edm)**2
def cmgamma(edm,enu,mdm,costh):
    return 1/np.sqrt(1 - cmvsquared(edm,enu,mdm,costh))

def Gammaphi(gchinu,mdm,mphi):
    return 3*gchinu**2*mphi*(1-mdm**2/mphi**2)**2/(16*np.pi)

# This function is model-dependent AND NOT FIXED YET#
def dsigmadcosthfv(gchi,gnu,mdm,mmed,Enu,costh):
    return hbarc**2 * Enu**2 * gnu**2 * gchi**2 * mdm**2 * (Enu**2 *(-1 + costh)**2 + mdm**2 * (1+costh) +Enu*(mdm-mdm*costh**2)) / (8*np.pi*(-mdm*mmed**2 + 2*Enu**2*mdm*(-1+costh)+Enu*mmed**2*(-1+costh))**2 * (Enu+mdm-Enu*costh)**2)

def dsigmadtnubar(t,s,gchinu,mdm,mmed):
    return hbarc**2 * gchinu**4 * (s - mdm**2)**2 / (32*np.pi*(s - mdm**2)**2 * ((s - mmed**2)**2 + mmed**2 * Gammaphi(gchinu,mdm,mmed)**2))
def dsigmadtnu(t,s,gchinu,mdm,mmed):
    u = 2*mdm**2 - t - s
    return hbarc**2 * gchinu**4 * (mdm**2 - u)**2 / (32*np.pi*(s - mdm**2)**2 * (mmed**2 - u)**2)
def pauliblocking(t,edm,enu,mdm,costh,T,eferminu):
    s=2*edm*enu*(1-costh*np.sqrt(edm**2 - mdm**2)/edm) + mdm**2
    enufinal=np.sqrt(t*np.sqrt(s)/(8*enu*cmgamma(edm,enu,mdm,costh))*1/(t/s))
    if t>-s and t<0:
        return 1 - fermidirac(enufinal,T,eferminu)
    else:
        return 0
def pauliblockingtimesdsigmadtnu(t,edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    s=2*edm*enu*(1-costh*np.sqrt(edm**2 - mdm**2)/edm) + mdm**2
    result = pauliblocking(t,edm,enu,mdm,costh,T,eferminu) * dsigmadtnu(t,s,gchinu,mdm,mmed)
#    print(result)
    return result
def pbtsdtcovnu(y,edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    return pauliblockingtimesdsigmadtnu(-np.exp(y),edm,enu,mdm,costh,T,eferminu,gchinu,mmed)*(-1)*np.exp(y)
def integratedpauliblockingnu(edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    s=2*edm*enu*(1-costh*np.sqrt(edm**2 - mdm**2)/edm) + mdm**2
    return scipy.integrate.quad(pbtsdtcovnu,np.log((s-mdm**2)**2/s),np.log(0.0000000001),args=(edm,enu,mdm,costh,T,eferminu,gchinu,mmed))[0]#/s
def integratedblockingtimesprobabilitydistnu(enu,edm,mdm,costh,T,eferminu,gchinu,mmed):
    result = integratedpauliblockingnu(edm,enu,mdm,costh,T,eferminu,gchinu,mmed)*fermidiractimesdos(enu,T,eferminu)#/scipy.integrate.quad(fermidiractimesdos,0,10*np.max([eferminu,T]),args=(T,eferminu))[0]
# the second half of the above line is a redundant normalization factor which always integrates to approximately 1
#    print(result)
    return result

def pauliblockingtimesdsigmadtnubar(t,edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    s=2*edm*enu*(1-costh*np.sqrt(edm**2 - mdm**2)/edm) + mdm**2
    result = pauliblocking(t,edm,enu,mdm,costh,T,eferminu) * dsigmadtnubar(t,s,gchinu,mdm,mmed)
#    print(result)
    return result
def pbtsdtcovnubar(y,edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    return pauliblockingtimesdsigmadtnubar(-np.exp(y),edm,enu,mdm,costh,T,eferminu,gchinu,mmed)*(-1)*np.exp(y)
def integratedpauliblockingnubar(edm,enu,mdm,costh,T,eferminu,gchinu,mmed):
    s=2*edm*enu*(1-costh*np.sqrt(edm**2 - mdm**2)/edm) + mdm**2
    return scipy.integrate.quad(pbtsdtcovnubar,np.log((s-mdm**2)**2/s),np.log(0.0000000001),args=(edm,enu,mdm,costh,T,eferminu,gchinu,mmed))[0]#/s
def integratedblockingtimesprobabilitydistnubar(enu,edm,mdm,costh,T,eferminu,gchinu,mmed):
    return integratedpauliblockingnubar(edm,enu,mdm,costh,T,eferminu,gchinu,mmed)*fermidiractimesdos(enu,T,eferminu)#/scipy.integrate.quad(fermidiractimesdos,0,10*np.max([eferminu,T]),args=(T,eferminu))[0]
# the second half of the above line is a redundant normalization factor which always integrates to approximately 1


def p(costh,phi):
    return np.heaviside(phi,1.0)*np.heaviside(2*np.pi-phi,0.0)*np.heaviside(costh+1,1.0)*np.heaviside(1-costh,1.0)/(4*np.pi)

## I've just changed the total neutrino density to the electron neutrino density, i was inaccurately pauli blocking the total density before
def ratenue(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    if costh>=-1 and costh <=1:
## the following sets fermi energy to zero if set to zero
        fermienergyon=1.0
        enumax=10*np.max([fermienergyon*Efermie(r),temp(r)])
        smax = Mdm**2 + 2*(Edm*enumax + enumax*np.sqrt(Edm**2 - Mdm**2))
        widthfactor=3
        enures = (mmed**2 - Mdm**2)/(2*Edm*((1-costh*np.sqrt(Edm**2 - Mdm**2)/Edm)))
        #enures = (mmed**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enulower = ((mmed - widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enuupper = ((mmed + widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #print("integration limits are ")
        #print(enulower)
        #print(enuupper)
#        return np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]
        if mmed**2 < smax:
            #output = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2))
            output = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed)/(enures*2*np.sqrt(Edm**2 - Mdm**2))
            output2 = np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]
            print("Incorrect Calculation")
            return max(output,output2)
        else:
            #print(str(mmed)+">"+str(np.sqrt(smax)))
            #print(enumax)
            #print("Edm is "+str(Edm)+" with a dark matter mass of "+str(Mdm))
            output = np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]
            print(output)
            return output
   
    else:
        return 0

def ratenuebarantidm(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    if costh>=-1 and costh <=1:
## the following sets fermi energy to zero if set to zero
        fermienergyon=1.0
        enumax=10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)])
        smax = Mdm**2 + 2*(Edm*enumax + enumax*np.sqrt(Edm**2 - Mdm**2))
        widthfactor=3
        enures = (mmed**2 - Mdm**2)/(2*Edm*((1-costh*np.sqrt(Edm**2 - Mdm**2)/Edm)))
        #enures = (mmed**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enulower = ((mmed - widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enuupper = ((mmed + widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
#        return np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]
        if mmed**2 < smax:
            #return (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2))
            output1 = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed)/(2*enures*np.sqrt(Edm**2 - Mdm**2))
            output2 = np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]
            return max(output1,output2)
        else:
            #print(str(mmed)+">"+str(np.sqrt(smax)))
            #print(enumax)
            #print("Edm is "+str(Edm)+" with a dark matter mass of "+str(Mdm))
            return np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 - 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]

    else:
        return 0

def ratenuebar(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    if costh>=-1 and costh <=1:
        fermienergyon=1.0
        enumax=10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)])
        smax = Mdm**2 + 2*(Edm*enumax + enumax*np.sqrt(Edm**2 - Mdm**2))
        widthfactor=3
        enures = (mmed**2 - Mdm**2)/(2*Edm*((1-costh*np.sqrt(Edm**2 - Mdm**2)/Edm)))
        #enures = (mmed**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enulower = ((mmed - widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enuupper = ((mmed + widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
#        return np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]
        if mmed**2 < smax:
            #return (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2))
            output1 = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed)/(2*enures*np.sqrt(Edm**2 - Mdm**2))
            output2 = np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]
            return max(output1,output2)
        else:
            #print(str(mmed)+">"+str(np.sqrt(smax)))
            #print(enumax)
            #print("Edm is "+str(Edm)+" with a dark matter mass of "+str(Mdm))
            return np.heaviside(1 - np.abs(costh),1.0) * nnuebarintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*(-1)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(-1)*Efermie(r),gnuchi,mmed))[0]

    else:
        return 0

def ratenueantidm(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    if costh>=-1 and costh <=1:
        fermienergyon=1.0
        enumax=10*np.max([fermienergyon*Efermie(r),temp(r)])
        smax = Mdm**2 + 2*(Edm*enumax + enumax*np.sqrt(Edm**2 - Mdm**2))
        widthfactor=3
        enures = (mmed**2 - Mdm**2)/(2*Edm*((1-costh*np.sqrt(Edm**2 - Mdm**2)/Edm)))
        #enures = (mmed**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enulower = ((mmed - widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enuupper = ((mmed + widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
#        return np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]
        if mmed**2 < smax:
            #return (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2))
            output1 = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed)/(2*enures*np.sqrt(Edm**2 - Mdm**2))
            output2 = np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]
            return max(output1,output2)
        else:
            #print(str(mmed)+">"+str(np.sqrt(smax)))
            #print(enumax)
            #print("Edm is "+str(Edm)+" with a dark matter mass of "+str(Mdm))
            return np.heaviside(1 - np.abs(costh),1.0) * nnueintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*Efermie(r),gnuchi,mmed))[0]

    else:
        return 0

def ratenux(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    if costh>=-1 and costh <=1:
        fermienergyon=0.0
        enumax=10*np.max([fermienergyon*Efermie(r),temp(r)])
        smax = Mdm**2 + 2*(Edm*enumax + enumax*np.sqrt(Edm**2 - Mdm**2))
        widthfactor=3
        enures = (mmed**2 - Mdm**2)/(2*Edm*((1-costh*np.sqrt(Edm**2 - Mdm**2)/Edm)))
        #enures = (mmed**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enulower = ((mmed - widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
        #enuupper = ((mmed + widthfactor*Gammaphi(gnuchi,Mdm,mmed))**2 - Mdm**2)/(1+2*Edm - np.sqrt(Edm**2 - Mdm**2))
#        return 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0] + 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,np.max([0,enulower]),np.min([enuupper,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)])]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0]
        if mmed**2 < smax:
            #return (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2)) + (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed)/(2*Edm - 2*np.sqrt(Edm**2 - Mdm**2))
            output1 = (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnu(enures,Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed)/(2*enures*np.sqrt(Edm**2 - Mdm**2)) + (np.pi*mmed*Gammaphi(gnuchi,Mdm,mmed))*2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * integratedblockingtimesprobabilitydistnubar(enures,Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed)/(2*enures*np.sqrt(Edm**2 - Mdm**2))
            output2 = 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0] + 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0]
            return max(output1,output2)
        else:
            #print(str(mmed)+">"+str(np.sqrt(smax)))
            #print(enumax)
            #print("Edm is "+str(Edm)+" with a dark matter mass of "+str(Mdm))
            return 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnu,0,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0] + 2 * np.heaviside(1 - np.abs(costh),1.0) * nnuxintegral(r) * np.sqrt(1**2 + 2*beta(Edm,Mdm)*1*costh + beta(Edm,Mdm)**2) * p(costh,phi) * (c) * scipy.integrate.quad(integratedblockingtimesprobabilitydistnubar,0,10*np.max([fermienergyon*(0)*Efermie(r),temp(r)]),args=(Edm,Mdm,costh,temp(r),fermienergyon*(0)*Efermie(r),gnuchi,mmed))[0]

    else:
        return 0

##### Dark Matter Annihilation Back Into Neutrinos #####

# We are neglecting this effect because it is not resonant

##### Combining Trapping From Scattering And Annihilation #####

def ratedm(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    outvalue = ratenue(costh,phi,Edm,Mdm,r,gnuchi,mmed)+ratenuebar(costh,phi,Edm,Mdm,r,gnuchi,mmed)+ratenux(costh,phi,Edm,Mdm,r,gnuchi,mmed)
    #print("ratedm is ")
    #print(outvalue)
    return outvalue

def rateantidm(costh,phi,Edm,Mdm,r,gnuchi,mmed):
    return ratenueantidm(costh,phi,Edm,Mdm,r,gnuchi,mmed)+ratenuebarantidm(costh,phi,Edm,Mdm,r,gnuchi,mmed)+ratenux(costh,phi,Edm,Mdm,r,gnuchi,mmed)

def integratedratedm(Edm,Mdm,r,gnuchi,mmed):
    newoutput = ratedm(-1,0,Edm,Mdm,r,gnuchi,mmed)*2*np.pi
#    print(newoutput)
    return newoutput
def mfpdm(Edm,Mdm,r, gnuchi, mmed):#units of cm
    return (c * beta(Edm,Mdm))/(integratedratedm(Edm,Mdm,r,gnuchi,mmed))

def integratedrateantidm(Edm,Mdm,r,gnuchi,mmed):
    return rateantidm(-1,0,Edm,Mdm,r,gnuchi,mmed)*2*np.pi
def mfpantidm(Edm,Mdm,r, gnuchi, mmed):#units of cm
    return (c * beta(Edm,Mdm))/(integratedrateantidm(Edm,Mdm,r,gnuchi,mmed))

#replacing testavgenergy with temp for now. should eventually replace the whole max function with just the energy being produced
def testavgenergyintegrand(e,r):
    return e*fermidiractimesdos(e,temp(r),Efermie(r))
def testavgenergy(r):
    return scipy.integrate.quad(testavgenergyintegrand,0,np.inf,args=(r,))[0]
def patwardhanintegranddm(r,en,Mdm,gnuchi,mmed):
    #print("PI")
    return 1/mfpdm(en,Mdm,r,gnuchi,mmed)
#changing endpoint because Rnu is giving nan
def expectedcollisionsdm(rr,en,Mdm,gnuchi,mmed):
    xx1=np.linspace(rr,Rnu*0.99)
    yy1=[patwardhanintegranddm(rrr,en,Mdm,gnuchi,mmed) for rrr in xx1]

    cs=scipy.interpolate.CubicSpline(xx1,yy1)
    return scipy.integrate.quad(cs,rr,0.99*Rnu)[0]

def patwardhanintegrandantidm(r,en,Mdm,gnuchi,mmed):
    #print("PI")
    return 1/mfpantidm(en,Mdm,r,gnuchi,mmed)
#changing endpoint because Rnu is giving nan
def expectedcollisionsantidm(rr,en,Mdm,gnuchi,mmed):
    xx1=np.linspace(rr,Rnu*0.99)
    yy1=[patwardhanintegrandantidm(rrr,en,Mdm,gnuchi,mmed) for rrr in xx1]

    cs=scipy.interpolate.CubicSpline(xx1,yy1)
    return scipy.integrate.quad(cs,rr,0.99*Rnu)[0]

def suppressedemission(mdm, gnuchi, mmed, r):
    a=scipy.integrate.dblquad(emissivityintegrandaftercos,0,ecut,0,ecut,args=(mdm,gnuchi,mmed,Efermie(r),temp(r)))[0]
    if trapping == 1:
        me=massenclosed(r)
        norm=(scipy.integrate.dblquad(emissivitynormalizationaftercos,0,ecut,0,ecut,args=(mdm,gnuchi,mmed,Efermie(r),temp(r)))[0])*2.0
        #print(a)
        #print(norm)
        #print(a/norm)
        expcoldm=expectedcollisionsdm(r,a/norm,mdm,gnuchi,mmed)
        expcolantidm=expectedcollisionsantidm(r,a/norm,mdm,gnuchi,mmed)
#        print(expcoldm)
        return np.exp(-1*expcoldm)*a/2 + np.exp(-1*expcolantidm)*a/2
    elif trapping == 0:
        return a
    else:
        print("Error: Invalid trapping value")

##### Final Result #####

def emissionintegrand(r,mdm,gnuchi,mmed):
    return 4*np.pi*r*r*suppressedemission(mdm,gnuchi,mmed,r)

##### Scan Over Radii #####

emarray=[]
for x in np.linspace(5,22,35):
    em=emissionintegrand(x*km,dmmass*MeV,10**logcoupling,mediatormass)/erg
    print(str(x)+" km: "+str(em))
#    with open("fileout"+str(dmmass)+str(logcoupling)+".out","a") as ff:
#        ff.write(str(x)+" km: "+str(em)+"\n")
    emarray.append(em)
print(sum(emarray))
with open("supernovaoutput.out","a") as outfile:
    outfile.write(str(sum(emarray))+"\n")
