 .. role:: cpp(code)
    :language: c++

.. _containers:

ERF containers on Perlmutter
============================

The following is a brief introduction to ERF and containers on the NERSC Perlmutter platform.

For more details, please see `NERSC's detailed containers documentation <https://docs.nersc.gov/development/containers>`_, which also includes containers tutorials.

Container images can be built on one's desktop/laptop using a standard container framework such as Docker, Podman (Pod Manager), etc. or directly on a Perlmutter login node using ``podman-hpc``.  ``podman-hpc`` is a NERSC-developed wrapper that extends the capabilities of Podman for HPC.  Containers are run on Perlmutter using either ``podman-hpc`` or ``shifter`` (also developed at NERSC).  NERSC has a good `podman-hpc tutorial <https://docs.nersc.gov/development/containers/podman-hpc/podman-beginner-tutorial>`_.

Example ERF containerfile
~~~~~~~~~~~~~~~~~~~~~~~~~

The following is an example ERF containerfile with filename ``erf_containerfile``:

.. code:: shell

     1  FROM nvcr.io/nvidia/cuda:12.2.0-devel-ubuntu22.04
     2
     3  WORKDIR /app
     4
     5  RUN apt-get update -y && \
     6      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
     7      g++-12 gcc-12 gfortran-12 git libtool make tar autoconf automake wget python3 cmake
     8
     9  # MPICH to be swapped out later for Cray MPI
    10
    11  RUN wget https://www.mpich.org/static/downloads/4.2.2/mpich-4.2.2.tar.gz && \
    12      tar xzf mpich-4.2.2.tar.gz && cd mpich-4.2.2 && \
    13      ./configure CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 F77=/usr/bin/gfortran-12 FC=/usr/bin/gfortran-12 && \
    14      make -j8 && make install && \
    15      cd .. && rm -rf mpich-4.2.2 mpich-4.2.2.tar.gz
    16
    17  RUN mkdir /app/erf && cd /app/erf && wget https://github.com/erf-model/ERF/archive/refs/tags/24.06.tar.gz && \
    18    tar xzf 24.06.tar.gz && cd ERF-24.06/Submodules && \
    19    wget https://github.com/AMReX-Codes/amrex/releases/download/24.06/amrex-24.06.tar.gz && \
    20    tar xzf amrex-24.06.tar.gz && rmdir AMReX && mv amrex AMReX && cd .. && mkdir MyBuild && cd MyBuild && \
    21    cmake \
    22    -DCMAKE_C_COMPILER=mpicc \
    23    -DCMAKE_CXX_COMPILER=mpicxx \
    24    -DCMAKE_Fortran_COMPILER=mpif90 \
    25    -DCMAKE_BUILD_TYPE:STRING=Release \
    26    -DCMAKE_CUDA_ARCHITECTURES=80 \
    27    -DERF_ENABLE_MPI:BOOL=ON \
    28    -DERF_ENABLE_CUDA=ON \
    29    .. && \
    30    make -j8

Line numbers were added for instructional purposes but should not appear in containerfile.
The containerfile is available at https://github.com/erf-model/ERF/blob/development/Build/erf_containerfile

* Line 1 downloads a container base image from NVIDIA's container registry that contains the Ubuntu 22.04 operating system and CUDA 12.2.0
* Line 3 sets the working directory
* Lines 5-7 download the GNU 12 compilers and all the necessary utilities for building ERF in the container
* Lines 11-15 download the MPICH source code and build it.  At runtime this MPICH will get replaced by Perlmutter's Cray MPI
* Lines 17-30 wget the ERF and AMReX 24.06 tarballs and build with cmake/make



Build the container on Perlmutter using ``podman-hpc`` and using the containerfile ``erf_containerfile`` with name ``erf`` and tag ``1.00`` (``-t <name>:<tag>``)

   .. code:: shell

    podman-hpc build -t erf:1.00 -f erf_containerfile

In order to use this image in a job or access it from any other login node, one needs to migrate the image onto the $SCRATCH filesystem by issuing the following command:

.. code:: shell

  podman-hpc migrate erf:1.00

``podman-hpc images`` will display the following

.. code:: shell

  user@perlmutter:login12:~> podman-hpc images
  REPOSITORY                    TAG                         IMAGE ID      CREATED       SIZE        R/O
  localhost/erf                 1.00                        893605c3ee9b  5 hours ago   16.1 GB     true
  localhost/erf                 1.00                        893605c3ee9b  5 hours ago   16.1 GB     false

Note that ``localhost`` will not be needed for podman-hpc commands.

Run container on Perlmutter
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Submit the following slurm batch script in order to use the image in a job

.. code:: shell

  #!/bin/bash

  #SBATCH --account=<proj>
  #SBATCH --constraint=gpu
  #SBATCH --job-name=erf
  #SBATCH --nodes=1
  #SBATCH --time=0:05:00
  #SBATCH -q regular

  srun -N 1 -n 4 -c 32 --ntasks-per-node=4 --gpus-per-node=4 ./device_wrapper \
  podman-hpc run --rm --mpi --gpu -v /pscratch/sd/u/user/erf/abl:/run -w /run erf:1.00 \
  /app/erf/ERF-24.06/MyBuild/Exec/erf_exec CanonicalTests/ABL/inputs_smagorinsky amrex.use_gpu_aware_mpi=0

``device_wrapper`` script:

.. code:: shell

      #!/bin/bash
      # select_cpu_device wrapper script
      export CUDA_VISIBLE_DEVICES=$((3-$SLURM_LOCALID))
      exec $*

Arguments for ``podman-hpc run`` used above

* ``--rm`` removes the container after exit
* ``--mpi`` enables Cray MPI support (swaps MPICH in the container for Perlmutter's Cray MPI)
* ``--gpu`` enables NVIDIA GPU support
* ``-v /pscratch/sd/u/user/erf/abl:/run`` mounts ``/pscratch/sd/u/user/erf/abl`` on Perlmutter onto ``/run`` in the container
* ``-w /run`` makes the ``/run`` directory inside the container the working directory, i.e. any output from the ERF run will be written to the ``/run`` directory in the container, which will appear in the ``/pscratch/sd/u/user/erf/abl`` directory on Perlmutter.
* ``erf:1.00`` container name and tag
* ``/app/erf/ERF-24.06/MyBuild/Exec/erf_exec`` ERF binary in container

The remaining arguments are the normal ERF command line arguments.

Please issue ``podman-hpc --help`` for the help page and ``podman-hpc run --help`` for the ``podman-hpc run`` help page.

Container image libraries
~~~~~~~~~~~~~~~~~~~~~~~~~

Container image libraries provide a convenient way to store and share images.
The best known one is probably Docker Hub.  NERSC provides a private registry to its users via `registry.nersc.gov <https://docs.nersc.gov/development/containers/registry>`_.

In order to push the ERF image to Docker Hub, need to modify the tag, login to Docker Hub, and then push the image.

.. code:: shell

   podman-hpc tag erf:1.00 docker.io/docker_hub_username/erf:1.00
   podman-hpc login docker.io
   podman-hpc push docker.io/docker_hub_username/erf:1.00

Shifter container runtime
~~~~~~~~~~~~~~~~~~~~~~~~~

Shifter is a NERSC-developed tool that provides an alternative method for running containers on Perlmutter.   Recall that Shifter cannot be used to build images. `NERSC's containers documentation <https://docs.nersc.gov/development/containers>`_ provides an introduction to shifter including a tutorial.

Use the ``shifterimg pull`` command to pull images directly from Docker Hub and it will automatically convert your Docker image into Shifter format.

Need to first login to Docker Hub, then pull.  ``--user nersc_user`` will restrict usage of the image to only ``nersc_user``.

.. code:: shell

   shifterimg login docker.io
   shifterimg -v --user nersc_user pull docker_hub_username/erf:1.00

Submit the following slurm batch script in order to use the image in a job

.. code:: shell

  #!/bin/bash

  #SBATCH --account=<proj>
  #SBATCH --constraint=gpu
  #SBATCH --job-name=erf
  #SBATCH --nodes=1
  #SBATCH --time=0:05:00
  #SBATCH -q regular
  #SBATCH --image=docker_hub_username/erf:1.00 # for shifter, not podman-hpc
  #SBATCH --module=mpich,gpu  # for shifter, not podman-hpc; CPU-only MPI
  ##SBATCH --module=cuda-mpich  # for shifter, not podman-hpc; GPU-Aware MPI
  #SBATCH --volume="<$SCRATCH/my_erf_run_dir>:/run"  # for shifter, not podman-hpc

  srun -N 1 -n 4 -c 32 --ntasks-per-node=4 --gpus-per-node=4 ./device_wrapper \
  shifter \
  /app/erf/ERF-24.06/MyBuild/Exec/erf_exec CanonicalTests/ABL/inputs_smagorinsky amrex.use_gpu_aware_mpi=0



Common Issues
~~~~~~~~~~~~~

* Using ``podman`` rather than ``podman-hpc`` on Perlmutter (best to always use ``podman-hpc``)
* Before issuing ``podman-hpc migrate <name>:<tag>`` after having issued the command earlier with identical ``<name>:<tag>``, if want to keep the same name, please change the ``<tag>`` to one that has not been used previously.  If want to use an identical ``<name>:<tag>`` used in a previous ``podman-hpc migrate`` command, please first issue ``podman-hpc rmsqi <name>:<tag>`` to delete the old image.  Otherwise could potentially end up with errors such as

    .. code:: shell

      Error: read-only image store assigns the same name to multiple images

  and will have resort to `various methods <https://docs.nersc.gov/development/containers/podman-hpc/overview/#troubleshooting>`_ to get out of the bad configuration state.

* The default containerfile is a file called ``Containerfile`` (case sensitive).  When that file is being used, can replace ``-f erf_containerfile`` with a period:

   .. code:: shell

    podman-hpc build -t erf:1.00 .

  Note that for this case, the period is mandatory. Here it does not denote the end of a sentence.

.. _containers_script:

Building a checked ERF image with a script
==========================================

``Build/containers/build_erf_container.sh`` builds an ERF image from one ERF commit and pinned dependencies, then
checks it. It is the container counterpart of the ``Build/cmake*.sh`` scripts: one command, run from an ERF checkout.

.. code:: shell

   Build/containers/build_erf_container.sh --target cpu
   Build/containers/build_erf_container.sh --target perlmutter-gpu --engine podman-hpc --jobs 16

``--target cpu`` (the default) builds for the architecture of the machine it runs on, x86_64 or aarch64, with Open MPI.
``--target perlmutter-gpu`` builds for the A100 GPUs of Perlmutter (``sm_80``, CUDA 13) with an MPICH that
``podman-hpc run --mpi`` replaces with Cray MPICH, as in the sections above. ``--erf`` names the commit (default: the
checkout's ``HEAD``), ``--erf-sha256`` stops the build unless the ERF source has a known hash, ``--engine`` picks
``podman-hpc``, ``docker`` or ``podman``, ``--tag`` names the image and ``--no-check`` skips the checks. ``--help`` lists them.

What the script does
~~~~~~~~~~~~~~~~~~~~

1. Downloads each dependency named in ``Build/containers/sources.urls`` and stops unless it matches its sha256 in
   ``Build/containers/sources.sha256`` (MPICH 4.2.2 or Open MPI 4.1.8, FFTW 3.3.10, HDF5 1.14.6, NetCDF-C 4.9.3,
   NetCDF-Fortran 4.6.2).
2. Makes the ERF source as a tarball: a fresh clone of the checkout at the commit, with every submodule, packed so
   that the same commit always gives the same file, and prints its sha256. Record it, and pass it back with
   ``--erf-sha256`` to rebuild exactly the same source.
3. Builds the image from ``Build/containers/Containerfile.cpu`` or ``Build/containers/Containerfile.perlmutter-gpu``.
   Every base image is named by its digest, not only its tag, so a rebuild starts from the same image. MPI is built
   with its Fortran bindings (NetCDF-Fortran and RRTMGP need them), then parallel HDF5 and NetCDF
   (``Build/containers/build_deps.sh``; ERF's NetCDF interface needs parallel NetCDF even on one rank), then ERF with
   the options in ``Build/containers/erf_cpu.cmake`` or ``Build/containers/erf_gpu_sm80.cmake``.
4. Runs ``Build/containers/check_image.sh`` inside the image (``cpu`` only; the GPU image is checked on a GPU node,
   below). It checks that ``ldd`` finds every library of ``erf_exec`` and ``fcompare``; that
   ``erf_exec --validate-input`` accepts a regression deck (``Exec/RegTests/Couette_Poiseuille/inputs_couette_x``,
   copied into the image); that a two-step run of the deck finishes on one rank and with ``mpirun`` on four, each writing
   a plotfile with its ``job_info``; and that ``fcompare`` finds the two plotfiles equal. It prints ``CHECK PASS`` or
   ``CHECK FAIL``.
5. Prints a line naming the image, its id, the ERF commit and the source hash. Keep it with the runs made from the image.

The CPU image sets ``OMPI_MCA_plm=isolated``: there is no ``ssh`` in it, and Open MPI's default launcher needs one even
to start a single process. One container is one node.

To check the GPU image on a Perlmutter GPU node:

.. code:: shell

   srun -N 1 -n 1 --gpus-per-node=1 podman-hpc run --rm --mpi --gpu erf:<commit>-perlmutter-gpu /opt/erf/check/check_image.sh

Which pathways have been run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A pathway marked *untested* has not been run with these files; it is not known to work.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Pathway
     - What has been run
   * - CPU image, x86_64
     - Built and checked with this script, as written here, on an x86_64 Linux workstation with ``docker`` (December 2026,
       ERF ``837f10c0``): ``CHECK PASS``. ``--validate-input`` passed on the Couette deck; the two-step runs finished on one
       rank and on four; ``fcompare -a`` found the two plotfiles equal (zero difference in every field). The ERF source
       tarball was made twice with the same sha256. The image is about 0.14 GB. Nothing heavier than two steps of the
       deck has been run in it.
   * - CPU image, aarch64 (for example an AWS Graviton instance)
     - *Untested with this file.* An image from a closely related recipe (Open MPI 4.1.8, the same dependency builds,
       the isolated launcher) was built natively on a Graviton instance with ``docker buildx`` and checked there in
       December 2026: ``erf_exec --validate-input`` passed on the Couette deck, and two-step runs finished on one and four
       ranks. Build on the Arm machine itself; building for Arm on x86 through emulation has not been tried.
   * - A thin image built on top of an ERF image (``FROM <image>@sha256:<digest>`` plus ``COPY``, no ``RUN``)
     - *Untested.* No such image has been built yet.
   * - Perlmutter GPU (``--target perlmutter-gpu``)
     - *Untested with this file.* The recipe it is cut down from (the same MPICH 4.2.2 build and checks, CUDA 13,
       ``sm_80``, three executables) was built with ``podman-hpc`` on a Perlmutter compute node in November 2026 and ran on
       two GPU nodes with Cray MPICH, with GPU-aware MPI on and off; a radiation check (RRTMGP every step, one GPU and
       four) passed. A comparison of that image's results against a native Perlmutter build has not been run. An earlier
       CUDA 13 image matched a native build with ``fcompare`` at smoke scale.
   * - Polaris (ALCF)
     - *Untested with these files.* Earlier Apptainer images of ERF ran on Polaris with both the image's MPI and the
       host's, and matched Perlmutter native results to about 1e-12 in the thermodynamic fields and 1e-9 in the
       velocities. A native Polaris build with Kokkos 5.1.0 and CUDA 13 crashed at RRTMGP's first call with radiation on;
       an image with Kokkos 4.5.1 ran through it. Neither target here is built for Polaris.
   * - Aurora (ALCF)
     - *Untested.* No ERF container has been built or run on Aurora; there is no SYCL target here.

Running the image from a login node or a tool server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When something on a facility login node starts the container -- a batch script, a command line, or a tool server
that an agent uses (an MCP server, for example) -- keep the container narrower than the program that starts it:

* Run it under your own facility identity. Put no cloud credentials, tokens or API keys into the image or its
  environment; the image needs none to build or run ERF.
* Let the program on the login node provide the tools. The container runs ERF on the files mounted into it, and
  reaches no other service on its own.

A token in a container's environment is readable by everything the container runs, including any shell an agent
opens in it.
