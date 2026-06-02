#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 12 17:04:31 2024

@author: Joris Heyman

=============== CUDADE =======================================

A python FVM solver for the Advection Diffusion Equation on GPU
2nd Order with flux limiter (superbee or minmod)

==============================================================

"""
#%% INIT functions
#%reset -f

import os
import shutil
import matplotlib.pyplot as plt
import numpy as np
import h5py
from scipy.fft import fftfreq
import time
import cupy as cp
import cupyx
from cupyx.scipy.ndimage import gaussian_filter

print(cp.cuda.runtime.getDeviceProperties(0))

# Clean GPU memory
mempool = cp.get_default_memory_pool()
pinned_mempool = cp.get_default_pinned_memory_pool()
mempool.free_all_blocks()
pinned_mempool.free_all_blocks()


#Function to define default Boundary conditions
def add_bnd_default(c,n):
	# Standard BC dirichlet with c=0 on boundaries
	# Define extended array with ghost cells
	cbnd=cp.zeros((c.shape[0]+2*n,c.shape[1]+2*n,c.shape[2]+2*n))
	cbnd[n:-n,n:-n,n:-n]=c
	return cbnd

def ADE(dt,dx,c0,u,v,w,k,boundary=add_bnd_default,diffusion=1e-6,nbnd=3,
		method='fluxlim',limiter='superbee', D = 0, kxyz=0, 
		mean_gradient=False):
	"""
	Explicitely evolve c0 of one time step dt according to the Advection Diffusion Equation 
	
	The scheme is a cupy GPU implementation of the 2nd-order Finite Volume Method with flux limiter (see Leveque's book')
	
	Diffusion is computed with spectral method on time splitting
	
	Parameters
	----------
	dt : float
		Time step. Should obey CFL < 1.
	dx : float
		Mesh size
	c0 : (m,p,k) float
		Scalar concentration field
	u : (m,p,k) float
		Flow velocity in axis 1.
	v : (m,p,k) float
		Flow velocity in axis 0.
	w : (m,p,k) float
		Flow velocity in axis 2.
	k : (m,p,k) float
		Permeability field
	boundary : fct, optional
		Founction that set the boundary conditions on the side of the domain. The default is add_bnd.
	diffusion : float, optional
		Molecular Diffusivity. The default is 1e-6.
	nbnd : int, optional
		Number of ghost cells for boundaries. The default is 3.
	method : str, optional
		Only one method implemented. The default is 'fluxlim'.
	limiter : str, optional
		Type of flux limiter. The default is 'superbee'.

	Returns
	-------
	c0 : (m,p,k) float
		Evolved scalar field at t+dt.

	"""
	c0bnd=boundary(c0,nbnd)
	if method=='fluxlim':
		
		# x is axis 1
		vel=u
		
		dQ_m3_2=cp.diff(c0bnd,axis=1)[nbnd:-nbnd,nbnd-2:-nbnd-1,nbnd:-nbnd]
		dQ_p1_2=cp.diff(c0bnd,axis=1)[nbnd:-nbnd,nbnd:-nbnd+1,nbnd:-nbnd]
		dQ_m1_2=cp.diff(c0bnd,axis=1)[nbnd:-nbnd,nbnd-1:-nbnd,nbnd:-nbnd]
		dQ_p3_2=cp.diff(c0bnd,axis=1)[nbnd:-nbnd,nbnd+1:-nbnd+2,nbnd:-nbnd]
		
		# theta_i-1/2
		theta_m1_2=dQ_m3_2/dQ_m1_2
		theta_m1_2[vel<0]=dQ_p1_2[vel<0]/dQ_m1_2[vel<0]
		
		# theta_i+1/2
		theta_p1_2=dQ_m1_2/dQ_p1_2
		theta_p1_2[vel<0]=dQ_p3_2[vel<0]/dQ_p1_2[vel<0]
		
		theta_m1_2[~cp.isfinite(theta_m1_2)]=1.
		theta_p1_2[~cp.isfinite(theta_p1_2)]=1.
		
		#Minmod
		if limiter=='minmod':
			phi_m1_2=minmod(ones,theta_m1_2) 
			phi_p1_2=minmod(ones,theta_p1_2)
		
		if limiter=='superbee':
			phi_m1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_m1_2)),cp.minimum(2,theta_m1_2))
			phi_p1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_p1_2)),cp.minimum(2,theta_p1_2))

		nu=vel*dt/dx
		
		dc=-nu*dQ_m1_2-1/2.*nu*(1-nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc_neg=-nu*dQ_p1_2+1/2.*nu*(1+nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc[vel<0]=dc_neg[vel<0]
		c0=c0+dc
		
		# y is axis 0 !
		c0bnd=boundary(c0,nbnd)
		vel=v
		
		dQ_m3_2=cp.diff(c0bnd,axis=0)[nbnd-2:-nbnd-1,nbnd:-nbnd,nbnd:-nbnd]
		dQ_p1_2=cp.diff(c0bnd,axis=0)[nbnd:-nbnd+1,nbnd:-nbnd,nbnd:-nbnd]
		dQ_m1_2=cp.diff(c0bnd,axis=0)[nbnd-1:-nbnd,nbnd:-nbnd,nbnd:-nbnd]
		dQ_p3_2=cp.diff(c0bnd,axis=0)[nbnd+1:-nbnd+2,nbnd:-nbnd,nbnd:-nbnd]
		
		# theta_i-1/2
		theta_m1_2=dQ_m3_2/dQ_m1_2
		theta_m1_2[vel<0]=dQ_p1_2[vel<0]/dQ_m1_2[vel<0]
		
		# theta_i+1/2
		theta_p1_2=dQ_m1_2/dQ_p1_2
		theta_p1_2[vel<0]=dQ_p3_2[vel<0]/dQ_p1_2[vel<0]
		
		theta_m1_2[~cp.isfinite(theta_m1_2)]=1.
		theta_p1_2[~cp.isfinite(theta_p1_2)]=1.
		
		#Minmod
		if limiter=='minmod':
			phi_m1_2=minmod(ones,theta_m1_2) 
			phi_p1_2=minmod(ones,theta_p1_2)
		
		if limiter=='superbee':
			phi_m1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_m1_2)),cp.minimum(2,theta_m1_2))
			phi_p1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_p1_2)),cp.minimum(2,theta_p1_2))

		nu=vel*dt/dx
		dc=-nu*dQ_m1_2-1/2.*nu*(1-nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc_neg=-nu*dQ_p1_2+1/2.*nu*(1+nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc[vel<0]=dc_neg[vel<0]
		c0=c0+dc
		
		# z
		c0bnd=boundary(c0,nbnd,direction=2)
		vel=w
		
		dQ_m3_2=cp.diff(c0bnd,axis=2)[nbnd:-nbnd,nbnd:-nbnd,nbnd-2:-nbnd-1]
		dQ_p1_2=cp.diff(c0bnd,axis=2)[nbnd:-nbnd,nbnd:-nbnd,nbnd:-nbnd+1]
		dQ_m1_2=cp.diff(c0bnd,axis=2)[nbnd:-nbnd,nbnd:-nbnd,nbnd-1:-nbnd]
		dQ_p3_2=cp.diff(c0bnd,axis=2)[nbnd:-nbnd,nbnd:-nbnd,nbnd+1:-nbnd+2]
		
		# theta_i-1/2
		theta_m1_2=dQ_m3_2/dQ_m1_2
		theta_m1_2[vel<0]=dQ_p1_2[vel<0]/dQ_m1_2[vel<0]
		
		# theta_i+1/2
		theta_p1_2=dQ_m1_2/dQ_p1_2
		theta_p1_2[vel<0]=dQ_p3_2[vel<0]/dQ_p1_2[vel<0]
		
		theta_m1_2[~cp.isfinite(theta_m1_2)]=1.
		theta_p1_2[~cp.isfinite(theta_p1_2)]=1.
		
		#Minmod
		if limiter=='minmod':
			phi_m1_2=minmod(ones,theta_m1_2) 
			phi_p1_2=minmod(ones,theta_p1_2)
		
		if limiter=='superbee':
			phi_m1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_m1_2)),cp.minimum(2,theta_m1_2))
			phi_p1_2=cp.maximum(cp.maximum(0,cp.minimum(1,2*theta_p1_2)),cp.minimum(2,theta_p1_2))

		nu=vel*dt/dx
		dc=-nu*dQ_m1_2-1/2.*nu*(1-nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc_neg=-nu*dQ_p1_2+1/2.*nu*(1+nu)*(phi_p1_2*dQ_p1_2-phi_m1_2*dQ_m1_2)
		dc[vel<0]=dc_neg[vel<0]
		c0=c0+dc
		
	if mean_gradient:
		# Case of a mean gradient in the z direction adding a source term
		c0-=1*w*dt
	
	if dispersion:
		c0bnd=boundary(c0,nbnd)
		gradC=cp.array([cupyx.scipy.fft.ifft(1j*kxyz[i]*cupyx.scipy.fft.fft(c0bnd,axis=i),axis=i) for i in range(3)])
		Dk=0
		for i in range(3):
			Dk+=1j*kxyz[i]*cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(cp.sum(D[i,:]*gradC,axis=0),axis=1),axis=0),axis=2)
		#Dk=1j*kx*fft(fft(fft(Dx*c0_x,axis=1),axis=0),axis=2) + 1j*ky*fft(fft(fft(Dy*c0_y,axis=0),axis=1),axis=2)+ 1j*kz*fft(fft(fft(Dz*c0_z,axis=2),axis=0),axis=1)
		c0f=cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(c0bnd,axis=0),axis=1),axis=2)
		c0f+=Dk*dt
	# 		c0f=cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(c0bnd,axis=0),axis=1),axis=2)
	# 		c0f=c0f*np.exp(-k**2*diffusion*dt)
		c0bnd=np.real(cupyx.scipy.fft.ifft(cupyx.scipy.fft.ifft(cupyx.scipy.fft.ifft(c0f,axis=2),axis=1),axis=0))
		c0=c0bnd[nbnd:-nbnd,nbnd:-nbnd,nbnd:-nbnd]

	if diffusion>=0:
		# Run diffusion on boundary extended field
		c0bnd=boundary(c0,nbnd)
		c0f=cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(cupyx.scipy.fft.fft(c0bnd,axis=0),axis=1),axis=2)
		c0f=c0f*np.exp(-k**2*diffusion*dt)
		c0bnd=np.real(cupyx.scipy.fft.ifft(cupyx.scipy.fft.ifft(cupyx.scipy.fft.ifft(c0f,axis=2),axis=1),axis=0))
		c0=c0bnd[nbnd:-nbnd,nbnd:-nbnd,nbnd:-nbnd]
	return c0


def build_dispersion(u,v,w,nbnd,alphaL=0.1,alphaT=0.01):#Dm=1e-4,
	# build dispersion matrix
	V=np.array([u,v,w])
	Vn=np.sum(V**2,axis=0)**0.5
	#Pe_f=np.mean(Vn)#/Dm
	D=np.zeros((3,3,u.shape[0]+2*nbnd,u.shape[1]+2*nbnd,u.shape[2]+2*nbnd))
	for i in range(3):
		for j in range(3):
			D[i,j,nbnd:-nbnd,nbnd:-nbnd,nbnd:-nbnd]=(alphaT*Vn)*(i==j)+(alphaL-alphaT)*V[i,:,:,:]*V[j,:,:,:]/Vn
	# Fill boundaries with periodicity 
	n=nbnd
	D[:,:,:,:,:n]=D[:,:,:,:,-2*n:-n]
	D[:,:,:,:,-n:]=D[:,:,:,:,n:2*n]
	# x
	D[:,:,:,:n,:]=D[:,:,:,-2*n:-n,:]
	D[:,:,:,-n:,:]=D[:,:,:,n:2*n,:]
	# y
	D[:,:,:n,:,:]=D[:,:,-2*n:-n,:,:]
	D[:,:,-n:,:,:]=D[:,:,n:2*n,:,:]
	# make corners periodic
	D[:,:,:n,:,:n]=D[:,:,-2*n:-n,:,-2*n:-n]
	D[:,:,-n:,:,:n]=D[:,:,n:2*n,:,-2*n:-n]
	D[:,:,:n,:,-n:]=D[:,:,-2*n:-n,:,n:2*n]
	D[:,:,-n:,:,-n:]=D[:,:,n:2*n,:,n:2*n]
	
	D[~np.isfinite(D)]=0
	return D

#%% Continuous Injection Simple Push Solved Sequentially

# FILENAMES is a hdf5 file containing information about the flow,
# for instance obtained in Openfoam with 'ux', 'uy' and 'uz',
# velocities along axis 1, 0 and 2 respectively.
#FILENAMES=["stokes_100beads_200x400x200"]
#impermeable=True #: Impose no-flux condition on solid boundaries. 

# geometry is a hdf5 file containing information about the solid boundaries, and distance transform in the case 
# impermeable boundaries are used.
#geometry='100beads_200x400x200'

# Test case with uniform velocity
FILENAMES=["uniform"]
nz_hom = 150 #: z size of the test domain
ny_hom = 150 #: y size of the test domain
impermeable=False #: No solid boundary to consider

DIFFUSION=[3e-4] #: Values of molecular diffusivity to use

# =============================================================================
# Domain size and partitions
# =============================================================================
ntile=[1,1,1] #: Tiling of the domain. Keep the 1 axis to 1 since it is the axis which will be solved sequentially
ngrid_factor=1 #: Increase grid resolution by a factor to reach higher Peclet
N=100  #: Partition the domain into smaller domains of size N (voxel) along axis 1, solved in serie till steady state is reached
kN=5 #: Number of sub-domains to compute. Final domain size along axis 1 will be N*kN
nbnd=10#: Ghost cells on the sides of the domain (Should be large enough to avoid periodic contaminations from the spectral diffusive step)
diam= 44 #: arbitrary lengthscale (in voxel) to compute Péclet number
scale=0.01 #: Arbitrary grid size scaling factor
dx=scale/ngrid_factor #: grid size of the uniform mesh


# =============================================================================
# Simulation parameters
# =============================================================================
nta=3.0#: Number of advection times to compute to reach the steady state 
SAVE=False #: Save raw data of the push and pull phases as well as animations avi files
folder='/data1/joris/' #: base folder where to find the velocity file
suffix='front_seq' #: suffix for saving result file
it_plot = 100 #: Plot fields every it_plot
cfl=0.9 #: Target Courrant-Freidrich-Levy Condition. Should be smaller and close to 1
method='fluxlim' #: Only one method is implementedfor the moment
limiter='superbee' #: flux limiter, can be superbee or minmod
mean_gradient=False #: impose a mean gradient by a source term (experimental) do not use


# =================Dispersive transport (experimental, do not use) ============
dispersion = False
alphaL = 10000*dx # longitudinal dispersivity [m]
alphaT = 0.1*alphaL # longitudinal dispersivity  [m]
cfl_disp= 0.05 # should be smaller than 0.1 to be stable
# =============================================================================


# =============================================================================
# Boundary conditions
# =============================================================================
injection='point' #: type of upstream scalar boundary condition (front or point)
cback=0.01 #: background concentration
cmax=0.99 #: peak concentration
# If point, point injection locations and radius
y0=np.uint16(np.array([40,105,90,60,110])*ngrid_factor) #: injection y location (in pixels)
z0=np.uint16(np.array([100,90,125,45,60])*ngrid_factor) #: injection z location (in pixels)
R0=np.array([2.5])*ngrid_factor #: injection radius
# =============================================================================

# =============================================================================
# Loop on several simulations parameters (optional)
# =============================================================================
for r0 in R0:
	for filename in FILENAMES:
		for diffusion in DIFFUSION:
			# Get dimensions
			if filename=='uniform':
				nz=nz_hom
				ny=ny_hom
				nx=N
				dimensions=np.array([ny,nx,nz])
				BND_id0=[]
				BND_id1=[]
				BND_id2=[]
			else:
				if impermeable:
					F2=h5py.File(folder+geometry+'.hdf5','r') # created in Packing/Packing.py
				F=h5py.File(folder+filename+'.hdf5','r') # created in Packing/Packing.py
				dimensions=F["ux"].shape
			#: Array to save sequential scalar field
			PUSH=np.array([]).reshape(dimensions[0]*ngrid_factor*ntile[0],-1,dimensions[2]*ngrid_factor*ntile[2])
# =============================================================================
# 			Loop over sequence of slabs in axis 1
# =============================================================================
			for ix in range(kN):
				if filename=='uniform':
					u=np.ones((ny,nx,nz))
					v=np.zeros((ny,nx,nz))
					w=np.zeros((ny,nx,nz))
					K=np.ones((ny,nx,nz))
				else:
	#				F=h5py.File(folder+filename+'.hdf5','r') # created in Packing/Packing.py
					# get coordinates of the limit of the periodic domain
					ix0=np.mod(ix*N,dimensions[1])
					ix2=np.mod((ix+1)*N+nbnd,dimensions[1]) #: take a slightly larger domain in x direction to enforce no flux in output
					if ix2<ix0:
						ix1 = dimensions[1]-1
					else:
						ix1=ix2
						ix2=0
					
					ur=np.concatenate((F["ux"][:,ix0:ix1,:],F["ux"][:,:ix2,:]),axis=1)
					vr=np.concatenate((F["uy"][:,ix0:ix1,:],F["uy"][:,:ix2,:]),axis=1)
					wr=np.concatenate((F["uz"][:,ix0:ix1,:],F["uz"][:,:ix2,:]),axis=1)
					Kr=np.concatenate((F["k"][:,ix0:ix1,:],F["k"][:,:ix2,:]),axis=1)
					if impermeable:
	#					F2=h5py.File(folder+geometry+'.hdf5','r') # created in Packing/Packing.py
						# indices of fluid closest point to apply noflux BC
						BND_id0r=np.concatenate((F2["solid_id0"][:,ix0:ix1,:],F2["solid_id0"][:,:ix2,:]),axis=1)
						BND_id1r=np.concatenate((F2["solid_id1"][:,ix0:ix1,:]-ix0,F2["solid_id1"][:,:ix2,:]+ix1-ix0),axis=1)
						BND_id2r=np.concatenate((F2["solid_id2"][:,ix0:ix1,:],F2["solid_id2"][:,:ix2,:]),axis=1)
						#F2.close()
					
					
					if ngrid_factor>1: 
# 						ur=refine(u,ngrid_factor)
# 						vr=refine(v,ngrid_factor)
# 						wr=refine(w,ngrid_factor)
# 						K=refine(Kr,ngrid_factor)
# 						BND_id0r=refine(BND_id0r,ngrid_factor,update_index=0)
# 						BND_id1r=refine(BND_id1r,ngrid_factor,update_index=1)
# 						BND_id2r=refine(BND_id2r,ngrid_factor,update_index=2)
						variables = ['ur','vr','wr','Kr','BND_id0r','BND_id1r','BND_id2r']
						for var in variables:
							exec(var+'_temp = np.zeros(ngrid_factor*np.array('+var+'.shape),dtype='+var+'.dtype)')
							for i in range(ngrid_factor):
								for j in range(ngrid_factor):
									for k in range(ngrid_factor):
										print(i,j,k)
										if var[0]=='B':# special case of noflux boundary correspondances
											if var == 'BND_id0r':
												exec(var+'_temp[i::ngrid_factor,j::ngrid_factor,k::ngrid_factor]='+var+'*ngrid_factor+i')
											if var == 'BND_id1r':
												exec(var+'_temp[i::ngrid_factor,j::ngrid_factor,k::ngrid_factor]='+var+'*ngrid_factor+j')
											if var == 'BND_id2r':
												exec(var+'_temp[i::ngrid_factor,j::ngrid_factor,k::ngrid_factor]='+var+'*ngrid_factor+k')
										else:
											exec(var+'_temp[i::ngrid_factor,j::ngrid_factor,k::ngrid_factor]='+var)
							exec(var+'=' + var+'_temp')
							exec(var+'_temp = None')

					#Tile in the 3 directions
					u=np.copy(np.tile(ur,ntile))
					v=np.copy(np.tile(vr,ntile))
					w=np.copy(np.tile(wr,ntile))
					K=np.copy(np.tile(Kr,ntile))
					
					
						
					if impermeable:
						BND_id0=np.copy(np.tile(BND_id0r,ntile))
						BND_id1=np.copy(np.tile(BND_id1r,ntile))
						BND_id2=np.copy(np.tile(BND_id2r,ntile))	
						for i,nti in enumerate(ntile): # correct boundary ids
							if nti>1 & i==0:
								for nt in np.arange(1,nti):
										BND_id0[nt*ur.shape[i]:(nt+1)*ur.shape[i],:,:]+=ur.shape[i]*nt #add this for indices in the tile direction
							if nti>1 & i==1:
								for nt in np.arange(1,nti):
										BND_id1[:,nt*ur.shape[i]:(nt+1)*ur.shape[i],:]+=ur.shape[i]*nt #add this for indices in the tile direction
							if nti>1 & i==2:
								for nt in np.arange(1,nti):
										BND_id2[:,:,nt*ur.shape[i]:(nt+1)*ur.shape[i]]+=ur.shape[i]*nt #add this for indices in the tile direction
						# correct id that have a larger size of the domain
						BND_id0=np.maximum(np.minimum(BND_id0,BND_id0.shape[0]-1),0)
						BND_id1=np.maximum(np.minimum(BND_id1,BND_id1.shape[1]-1),0)
						BND_id2=np.maximum(np.minimum(BND_id2,BND_id2.shape[2]-1),0)
						
					else:
						u=ur
						v=vr
						w=wr
						K=Kr
						if impermeable:
							BND_id0=BND_id0r
							BND_id1=BND_id1r
							BND_id2=BND_id2r
				
				# Define upstream Dirichlet condition (point /front injection)
				nx=u.shape[1]
				ny=u.shape[0]
				nz=u.shape[2]
				
				if ix==0: #first 
					x,y,z=np.meshgrid(np.arange(nx)*dx,np.arange(ny)*dx,np.arange(nz)*dx)
					c0bnd=np.zeros((ny,nbnd,nz))+cback
					if injection=='point':
						for i in range(len(y0)):
							c0bnd+=cmax*np.exp(-((y[:,:nbnd,:]-y0[i]*dx)**2+(z[:,:nbnd,:]-z0[i]*dx)**2)/2/(r0*dx)**2)
						c0bnd=cp.array(c0bnd)
					else:
						midy=c0bnd.shape[0]//2
						c0bnd[:midy,:,:]=cmax
				c0bnd=cp.array(c0bnd)
				
				#Define Frequency domain for diffusion step
				ky=2*np.pi*np.tile(fftfreq(ny+2*nbnd, d=dx).reshape(ny+2*nbnd,1,1),(1,nx+2*nbnd,nz+2*nbnd))
				kx=2*np.pi*np.tile(fftfreq(nx+2*nbnd, d=dx).reshape(1,nx+2*nbnd,1),(ny+2*nbnd,1,nz+2*nbnd))
				kz=2*np.pi*np.tile(fftfreq(nz+2*nbnd, d=dx).reshape(1,1,nz+2*nbnd),(ny+2*nbnd,nx+2*nbnd,1))
				k=cp.array(np.sqrt(ky**2+kx**2+kz**2))
				kxyz = 0
				D = 0
				if dispersion:
					kxyz = cp.array([ky,kx,kz])
					D = cp.array(build_dispersion(u,v,w,nbnd,alphaL=alphaL,alphaT=alphaT))
				
				
				um=np.mean(u[K>1e-8]) #: compute pore mean velocity, not mean velocity
				#: Normalize velocity field to get mean pore velocity = 1 and push to GPU
				u=cp.array(u/um)
				v=cp.array(v/um)
				w=cp.array(w/um)
				Kc=cp.array(K) # could be remove from gpu
				BND_id0=cp.array(BND_id0)
				BND_id1=cp.array(BND_id1)
				BND_id2=cp.array(BND_id2)
				
				um=1 #: force um to one since we have normalized the vel field
				ta=u.shape[1]*dx/um #: advection time over the axis 1
				
				if diffusion>0:
					Peclet=um*diam*dx/diffusion
				else:
					Peclet=np.inf
				print('Péclet number is :', Peclet)
				
				# COurrant Friedrich
				dt=cfl/cp.asnumpy(cp.max(cp.sqrt(u**2+v**2+w**2)))*dx
				
				if dispersion: # must obey max diffusion time step 
					dt_diff=cfl_disp* dx**2/D.max()
					dt=np.minimum(dt_diff,dt)
					
				print('Time step:',dt)
				
				# Maximum simulation time
				tmax=nta*ta
				
				# Initial condition
				x,y,z=np.meshgrid(np.arange(nx)*dx,np.arange(ny)*dx,np.arange(nz)*dx)
				c0=cp.zeros((ny,nx,nz))+cback
				if injection=='front':
					midy=c0.shape[0]//2
					c0[:midy,:,:]=cmax
					
				#c0=cp.array(c0)
				#c0[z<nz*dx/2.]=1
				#v=np.sin(x*n*dx/2/np.pi)
				#c0=np.zeros((n,n))
				#c0[y>n*dx/2]=1
				
				
				
				#Function to define Dirichlet Boundary conditions Upstream
				#c0bnd=((y[:,:nbnd,:]-y0*dx)**2+(z[:,:nbnd,:]-z0*dx)**2)<(r0*dx)**2
				def add_bnd_push(c,n,direction=0):
					
					# Reshape c to flatten the last dimension
					
					# Apply no flux inside grains by setting solid voxel concentration by the closest
					# fluid voxel concentration 
					if impermeable:
						c=c[BND_id0,BND_id1,BND_id2] #: impose no flux by filling with closest voxel
						# Smooth concentration field inside inclusions to avoid sharp gradients. The effect of this smoothing op should be studied
						cf=gaussian_filter(c,1.0)
						c[K==0]=cf[K==0]
					
					#if mean_gradient & (direction==2):
					#	c[w==0]-=1 # no flux with mean gradient
						# subtract mean gradient on the direction where the gradient is applied
						 
					# Could be removed in the case of a stable solution
					c=cp.minimum(cp.maximum(c,0),1)
					
					# Define extended boundary array with ghost cells
					cbnd=cp.zeros((c.shape[0]+2*n,c.shape[1]+2*n,c.shape[2]+2*n))
					cbnd[n:-n,n:-n,n:-n]=c
					
					#x periodic
				# 	cbnd[n:-n,:n,n:-n]=c[:,-n:,:]
				# 	cbnd[n:-n,-n:,n:-n]=c[:,:n,:]
				
					#x no flux
					#cbnd[n:-n,:n,n:-n]=c[:,n,:]
					#cbnd[n:-n,-n:,n:-n]=np.tile(c[:,-n,:].reshape(c.shape[0],1,c.shape[2]),(1,n,1))
					#Input
				# 	s=10
				# 	midy=(c.shape[0]+2*n)//2
				# 	midz=(c.shape[2]+2*n)//2
				# 	cbnd[midy-s:midy+s,:n+1,midz-s:midz+s]=1.0
				
					#x dirichlet upstream, no flux downstream
#					if injection=='point':
						#cbnd[midy-s:midy+s,:n,midz-s:midz+s]=1.0
					cbnd[n:-n,:n,n:-n]=c0bnd
						#cbnd[:,-n:,:]=0 #cbnd[:,-n-1,:] # no flux
# 					else:
# 						cbnd[:midy,:n,:]=cmax
# 						cbnd[midy:,:n,:]=cback
					
					# No flux on x downstream
					cbnd[n:-n,-n:,n:-n]=cp.tile(c[:,-1,:].reshape(c.shape[0],1,c.shape[2]),(1,n,1)) # no flux
	# # 				# No flux on x upstream
	# 				cbnd[n:-n,:n,n:-n]=cp.tile(c[:,0,:].reshape(c.shape[0],1,c.shape[2]),(1,n,1)) # no flux
					#x periodic
	# 				cbnd[:,:n,:]=cbnd[:,-2*n:-n,:]
	# 				cbnd[:,-n:,:]=cbnd[:,n:2*n,:]
					
					
					if injection=='point': #y fully periodic
						cbnd[:n,:,:]=cbnd[-2*n:-n,:,:]
						cbnd[-n:,:,:]=cbnd[n:2*n,:,:]
					else: # Dirichlet for front in axis 0
						cbnd[:n,:,:]=cmax
						cbnd[-n:,:,:]=cback
					
					#z periodic
					cbnd[:,:,:n]=cbnd[:,:,-2*n:-n]
					cbnd[:,:,-n:]=cbnd[:,:,n:2*n]
					
					# make corners also periodic
					cbnd[:n,:,:n]=cbnd[-2*n:-n,:,-2*n:-n]
					cbnd[-n:,:,:n]=cbnd[n:2*n,:,-2*n:-n]
					cbnd[:n,:,-n:]=cbnd[-2*n:-n,:,n:2*n]
					cbnd[-n:,:,-n:]=cbnd[n:2*n,:,n:2*n]
					
					return cbnd
				
				
				ones=cp.ones(c0.shape)
				def minmod(a,b):
					mm=np.copy(a)
					cond1=(np.abs(a)<=np.abs(b))*((a*b)>0)
					mm[cond1]=a[cond1]
					cond1=(np.abs(a)>np.abs(b))*((a*b)>0)
					mm[cond1]=b[cond1]
					cond1=(a*b)<0
					mm[cond1]=0
					return mm
				
				
				t=0
				it=0
				m=[]
				
# =============================================================================
# 				START OF THE ADVECTION-DIFFUSION EXPLICIT FVM
# =============================================================================
				while t < tmax :
					tini=time.time()
					c0=ADE(dt,dx,c0,u,v,w,k,boundary=add_bnd_push,diffusion=diffusion,nbnd=nbnd,
			   method=method,limiter=limiter,mean_gradient=mean_gradient,
			    D=D ,kxyz = kxyz)
					t=t+dt
					it=it+1
					print('seq',ix,'/',kN,'it',it,'mass',cp.sum(c0*Kc),'t/ta ',t/ta)
					m.append(cp.sum(c0))
					if np.mod(it,it_plot)==0:
						fig,ax=plt.subplots(1,3)
						#plt.imshow((cp.asnumpy(c0[y0,:,:])*K[y0,:,:]).T)
						[ax[i].imshow(cp.asnumpy(cp.mean(c0[:,:,:]*Kc,axis=i))) for i in range(3)]
						title=['xz','yz','yx']
						[ax[i].set_title(title[i]+' | {:1.0f} / {:1.0f}'.format(ix+1,kN)) for i in range(3)]
						plt.draw()
						plt.show()
						plt.pause(0.01)
# =============================================================================
# 				END OF THE ADVECTION-DIFFUSION EXPLICIT FVM
# =============================================================================
						
				# update c0bnd for next sequence iteration
				print('updating bnd')
				c0bnd=cp.copy(c0[:,-2*nbnd:-nbnd,:])
				# Save into array
				push=c0.get()*K
				PUSH=np.concatenate((PUSH,push[:,:-nbnd,:]),axis=1)
			
			

# =============================================================================
# 				Saving results
# =============================================================================
			if SAVE:
				#print('... making animations')
				#animate(np.swapaxes(PUSH,1,2),save=True,name=filename+'_{:1.1e}_'.format(diffusion)+injection,K=np.swapaxes(K,1,2))
				print('... saving data')
				import h5py
				File=h5py.File(folder+filename+'_D{:1.1e}'.format(diffusion)+'_r0{:1.1f}'.format(r0)+suffix+'_push.h5','w')
				File.create_dataset('c',data=PUSH, compression="gzip",chunks=(PUSH.shape[0],PUSH.shape[1],1))
				File.attrs['ta']=ta
				File.attrs['dx']=dx
				File.attrs['diam']=diam
				File.attrs['um']=um
				File.attrs['Peclet']=Peclet
				File.attrs['ngrid_factor']=ngrid_factor
				File.attrs['kN']=kN
				File.attrs['D']=diffusion
				File.close()
				