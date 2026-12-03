print(f'Becca says hi :)')
print(f'Louis says hi :)')

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import pickle
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
from shapely.plotting import plot_polygon
from scipy.interpolate import RegularGridInterpolator
import pylab as p
from scipy.interpolate import interp1d
from scipy.sparse import spdiags
from scipy.sparse.linalg import spsolve
from cycler import cycler
from matplotlib.patches import FancyArrowPatch
from collections.abc import Iterable
#Adjust plotting stuff :)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['figure.titlesize'] = 18
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.facecolor'] = 'gainsboro'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['axes.labelsize'] = 'large'
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['legend.facecolor'] = 'oldlace'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['axes.grid'] = True
#plt.rcParams['figure.constrained_layout.use'] = True

colors = ['teal','orchid', 'darkgoldenrod', 'firebrick' ]
linestyles = ['-', ':', '--', '-.']
custom_cycler = (cycler(color=colors) +
                 cycler(linestyle=linestyles)
)
plt.rc('axes', prop_cycle=custom_cycler)
DEBUG = False

x_grid_size = 1e3 #m
y_grid_size = 1e3 #m

x_size = 20e3 #m
y_size = 10e3 #m

#assuming that we are on a flat plane

#used for later (axis formatting)
m2km = lambda x, _: f'{x/1000:g}'

# vector of x and y length in meters
x = np.arange(0, x_size+x_grid_size, x_grid_size)
y = np.arange(0, y_size+y_grid_size, y_grid_size)
# create a 2D grid from x and y
X, Y = np.meshgrid(x, y)
if DEBUG:
    print (x, y)

# define the known west and east well hydropotentials
west_values = [np.array([0, 3, 6, 8])*1e3, np.array([967, 985, 1000, 990])]
east_values = [np.array([1, 4, 9])*1e3, np.array([965, 995, 970])]
# linear interpolate the west and east hydropotentials onto the y values
west_interp = interp1d(west_values[0], west_values[1], kind = 'linear', fill_value='extrapolate')(y)
east_interp = interp1d(east_values[0], east_values[1], kind = 'linear', fill_value='extrapolate')(y)

# Next include the north/south boundary interpolation
# using the interpolated values for east and western boundaries
north_values = [np.array([x[0], x[-1]]), np.array([west_interp[-1], east_interp[-1]])]
south_values = [np.array([x[0], x[-1]]), np.array([west_interp[0],east_interp[0]])]

north_interp = interp1d(north_values[0], north_values[1], kind='linear', fill_value='extrapolate')(x)
south_interp = interp1d(south_values[0], south_values[1], kind='linear', fill_value='extrapolate')(x)

if DEBUG:
    print(f"Eastern Boundary Interpolation: {east_interp}")
    print(f"Western Boundary Interpolation: {west_interp}")
    print(f"Northern Boundary interpolation: {north_interp}\n")
    print(f"Southern Boundary interpolation: {south_interp}")

# create the final array, and put hte interpolated values into it
full_steady_state = np.zeros( (len(x), len(y)) )
full_steady_state[:, 0] = south_interp
full_steady_state[:, -1] = north_interp
full_steady_state[0, :] = west_interp
full_steady_state[-1, :] = east_interp

# check the interpolated and known values
if DEBUG:
    plt.imshow(full_steady_state)
    plt.show()

# create the hydropotentials to solve for (within the boundary conditions)
Nx = len(x) - 2
Ny = len(y) - 2
# create the second difference matrix for the x and y s
x_Kform = [(np.ones(Nx)*-2), np.ones(Nx), np.ones(Nx)]
y_Kform = [(np.ones(Ny)*-2), np.ones(Ny), np.ones(Ny)]
Dxx = spdiags(x_Kform, [0, -1, 1], Nx, Nx) / x_grid_size**2
Dyy = spdiags(y_Kform, [0, -1, 1], Ny, Ny) / y_grid_size**2

# combine the x and y matrices to have the spatial 'center' difference (2D)
L = (sp.kron(sp.eye(Nx), Dyy) + sp.kron(Dxx, sp.eye(Ny)))
if DEBUG:
    plt.spy(L)
    plt.show()

# define the rhs array (the known values)
rhs_array = np.zeros( (Ny, Nx) )

# Assign the values within the RHS
# Using Fortran ordering! column-major order
# add the west and east
rhs_array[:,0] = west_interp[1:-1] / x_grid_size ** 2
rhs_array[:,Nx-1] =  east_interp[1:-1] / x_grid_size ** 2
# and the north and south values
rhs_array[0,:] = rhs_array[0,:] + south_interp[1:-1] / y_grid_size ** 2 # Plus the South values
rhs_array[Ny-1, :] = rhs_array[Ny-1, :] + north_interp[1:-1] / y_grid_size ** 2 # Add the Northern values

# Stretch out our grid into a giant column vector
# Using Fortran order
rhs_column = rhs_array.ravel(order = 'F')

# solve for the center hydropotenials
center_hydros = -spsolve(L, rhs_column)
# Reshape the output to a matrix
center_hydros = np.reshape(center_hydros, (Ny, Nx), order = 'F')
if DEBUG:
    plt.imshow(center_hydros)
    plt.show()
# Add the boundary values to the center of full_steady_state
full_steady_state = np.pad(center_hydros, pad_width=1, mode = 'constant', constant_values = 0)
full_steady_state[-1,  :] = north_interp
full_steady_state[0, :] = south_interp
full_steady_state[:, 0] = west_interp
full_steady_state[: , -1] = east_interp

if DEBUG:
    plt.imshow(full_steady_state)
    plt.show()

# Plot the steady state contours
fig, ax = plt.subplots(1, 1, figsize = (6 ,4) )
color_contour = ax.contourf(X, Y, full_steady_state)
contour = ax.contour(X, Y, full_steady_state, colors = 'k', linestyles = '--')
fig.colorbar(color_contour, ax = ax, label = "Hydropotential ($m^2s^{-2}$)")
ax.set_ylabel("Northing (km)")
ax.set_xlabel("Easting (km)")
ax.set_title("Steady State Hydropotential")
ax.xaxis.set_major_formatter(m2km)
ax.yaxis.set_major_formatter(m2km)
plt.show()


# Now we will add the contanimation and model it's path!
fig, ax = plt.subplots(1, 1, figsize = (6 ,4) )
#u, v = -dZ*K*hydrogradient in x, -dZ*K*hydrogradiant in y
# find the gradient in x and y
hydro_y_grad, hydro_x_grad = np.gradient(full_steady_state, y_grid_size, x_grid_size)
# Convert the hydropotential to head
g = 9.8 #m/s^2
head_x_grad = hydro_x_grad / g # unitless (m^2s^-2 / m^2s^-2)
head_y_grad = hydro_y_grad / g # unitless (m^2s^-2 / m^2s^-2)

contour = ax.contour(X, Y, full_steady_state, colors = 'k', linestyles = '--')
color_contour = ax.contourf(X, Y, full_steady_state)
fig.colorbar(color_contour, ax = ax, label = "Hydropotential ($m^2s^{-2}$)")
ax.quiver(X, Y, -hydro_x_grad, -hydro_y_grad)
ax.xaxis.set_major_formatter(m2km)
ax.yaxis.set_major_formatter(m2km)
ax.set_title("Flow Direction")
plt.show()



well_locs = [
            (7000,0), (8000,0), (9000,0),
            (10000,0), (11000,0), (12000,0),
            (13000,0), (14000,0), (15000,0)
]


def get_trajectory(K, dt, init_loc = (2500, 7500), ground_water_well = well_locs ):
    '''
    Function to calculate the trajectory of contamination within the speed field
    Stops when the parcel leaves the domain or enters the ground water well
    Locs are in meters, converted to km.
    INPUTS:
        K: float, hydraulic conductivity
            Hydraulic conductivity of the system
        init_loc: list [x_pos, y_pos]
            initial location of the contamination/thing to be trajectoried
        ground_water_well: list [ (x_pos, y_pos), (x2,y2), ... ]
            list of locations of ground water wells/areas to stop the trajectory
    '''
    # create list of locations
    pos_timeline = [init_loc]
    #create a domain poly to reference and ensure point is inside
    domain_poly = Polygon([(0,0),(x_size,0),(x_size,y_size),(0,y_size)])
    curr_point = Point(init_loc)
    well_poly = Polygon(ground_water_well)

    # Have the condition be that the current location is within the domain!
    within_bounds = domain_poly.contains(curr_point)
    if DEBUG:
        fig, ax = plt.subplots(1,1)
        plot_polygon(domain_poly, ax = ax)
        plt.show()
    dZ = 1 #m
    # interpolate the u,v to parcel grid
    # convert x,y hydropoten_grad to head_grad
    curr_u = -(K * head_x_grad * dZ)
    curr_v = -(K * head_y_grad * dZ)

    print(f"{curr_u.shape, y.shape, x.shape}")
    # put the u,v values onto the regular X,Y grid
    u_interpolator = RegularGridInterpolator( (y, x), curr_u)
    v_interpolator = RegularGridInterpolator( (y, x), curr_v)
    X_speed = u_interpolator((Y,X), method = 'linear')
    Y_speed = v_interpolator( (Y,X), method = 'linear')

    # helper function to find next loc
    def nextxy(loc):
        # separate x, y
        curr_x, curr_y = loc[0], loc[1]
        # calculate next step using simple x + dt*dx/dt
        next_x = curr_x + dt * u_interpolator( (curr_y, curr_x), method = 'linear' )
        next_y = curr_y + dt * v_interpolator( (curr_y, curr_x), method = 'linear' )
        # return the loc
        return [next_x, next_y]

    # set the current loc as the given loc
    curr_loc = init_loc
    # loop while the location is within the domain or not in the well
    while within_bounds:
        # get the next location
        curr_loc = nextxy(curr_loc)
        # make a point out of this location
        curr_point = Point(curr_loc)
        #https://stackoverflow.com/questions/36399381/whats-the-fastest-way-of-checking-if-a-point-is-inside-a-polygon-in-python
        # if the point is in the well or is not in the domain
        if (
            (well_poly.contains(curr_point)) #inside bad area
            or
            (not domain_poly.contains(curr_point)) #outside domain
        ):
            # set the bool to false
            within_bounds = False
        # add this position to the list
        pos_timeline.append(curr_loc)
    # return the array of x,y positions and the xy speed matricies
    return np.array(pos_timeline), X_speed, Y_speed

dt = 3600 # s
ks = np.round(np.linspace(0.05, 0.2, 10, endpoint=True), 2)
times = []
def get_time_estimates():
    for k in ks:
        print(f"Curr K is {k}")
        traj, tempx, tempy = get_trajectory( K = k, dt = dt)
        curr_time = traj.size * dt
        times.append(curr_time)
    with open('k_time_values.pkl', 'wb') as file:
        pickle.dump([ks, times],file)

#get_time_estimates()

with open('k_time_values.pkl', 'rb') as file:
    ks, times = pickle.load(file)

times = np.array(times) * (1 / 60) * (1 / 60) * (1 / 24) * (1 / 365) # seconds -> years
fig, ax = plt.subplots(1, 1)
#ax.quiver(X, Y, X_speed, Y_speed)
#contour = ax.contour(X, Y, curr_state, colors = 'k', linestyles = '--')
#color_contour = ax.contourf(X, Y, full_steady_state)
#ax.plot(traj[:,0], traj[:,1], color = 'WHITE')
ax.plot(ks, times)
ax.set_title("Dioxane Plume Contamination Time", pad = 20)
ax.set_ylabel('Contamination Time (years)')
ax.set_xlabel('Hydraulic Conductivity')
ax.set_yticks(range(20,120,10))
ax.plot(ks[0],times[0], label = f'Max = {times[0]:.2f} years',
        marker = '*', ms = '15', linestyle = 'None',
        )
ax.plot(ks[-1], times[-1], label = f'Min = {times[-1]:.2f} years',
        marker = '*', ms = '15', linestyle = 'None',
        )
ax.legend(markerscale = 0.8)
plt.show()



fig, ax = plt.subplots(1, 1)
ax.set_title("Dioxane Plume Trajectory")
ax.set_ylabel("Northing (km)")
ax.set_xlabel("Easting (km)")
# change the axes from km to m
#https://stackoverflow.com/questions/70434054/linearly-scale-axes-from-kilometers-to-meters-for-all-plots-in-matplotlib
ax.xaxis.set_major_formatter(m2km)
ax.yaxis.set_major_formatter(m2km)
traj, X_speed, Y_speed = get_trajectory( K = 0.2, dt = dt)
ax.quiver(X, Y, X_speed, Y_speed)
contour = ax.contour(X, Y, full_steady_state, colors = 'k', linestyles = '--')
color_contour = ax.contourf(X, Y, full_steady_state)
ax.plot(traj[:,0], traj[:,1], color = 'WHITE')
ax.plot(traj[0,0], traj[0, 1], label = 'Start',
        linestyle = 'None', marker = '*', ms = 10 )
well_poly = Polygon([(7000, 0), (7000, 10), (15000, 10), (15000, 0)])
plot_polygon(well_poly, ax = ax, label = 'Ground Water Well',
            color = 'White', add_points=False,
            linestyle = 'dashed',
            zorder = 5)
ax.legend()
plt.show()
