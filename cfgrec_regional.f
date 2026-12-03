SUBROUTINE CFGREC (kunit,arlcfg_file,nxp,nyp,nzp,level,nsfc,vsfc,n3dm,v3dm)

  IMPLICIT NONE

  INTEGER,      INTENT(IN)   :: kunit
  CHARACTER(80),INTENT(IN)   :: arlcfg_file
  INTEGER,      INTENT(IN)   :: nxp,nyp,nzp  
  REAL,         INTENT(IN)   :: level(:)
  INTEGER,      INTENT(IN)   :: nsfc
  CHARACTER(4), INTENT(IN)   :: vsfc(:)
  INTEGER,      INTENT(IN)   :: n3dm
  CHARACTER(4), INTENT(IN)   :: v3dm(:)

  CHARACTER(20) :: label(18) 
  INTEGER       :: k,n
  REAL          :: sig

  REAL          :: GRIDS(12), PARMAP(9)
  CHARACTER(80) :: south_text, west_text
  INTEGER       :: south_status, west_status
  COMMON / SETUP / GRIDS, PARMAP

! optional field label string
  DATA LABEL/'Model Type:','Grid Numb:','Vert Coord:','Pole Lat:',         &
    'Pole Lon:','Ref Lat:','Ref Lon:','Grid Size:','Orientation:',         &
    'Cone Angle:','Sync X Pt:','Sync Y Pt:','Sync Lat:','Sync Lon:',       &
    'Reserved:','Numb X pt:','Numb Y pt:','Numb Levels:'/

!-----------------------------------------------------------------------------
! set GRIDS variables using MERRA2 grid structure

! The original converter hardcodes a global grid. Regional subsets must
! advertise their true southwest corner or HYSPLIT places them at 0E,90S.
  CALL GET_ENVIRONMENT_VARIABLE('MERRA_ARL_SOUTH',south_text,STATUS=south_status)
  CALL GET_ENVIRONMENT_VARIABLE('MERRA_ARL_WEST',west_text,STATUS=west_status)
  IF(south_status.NE.0.OR.west_status.NE.0)THEN
     PRINT *,'MERRA_ARL_SOUTH and MERRA_ARL_WEST are required'
     STOP 1
  END IF
  READ(south_text,*)GRIDS(10)
  READ(west_text,*)GRIDS(11)
  GRIDS(1)=GRIDS(10)+0.5*(NYP-1)
  GRIDS(2)=GRIDS(11)+0.625*(NXP-1)

! reference lat (at which grid size specified)
  GRIDS(3)=0.5
  GRIDS(4)=0.625

! reference grid size
  GRIDS(5)=0.0

! grid orientation
  GRIDS(6)=0.0

! cone angle / tangent latitude
  GRIDS(7)=0.0

! synch point in x,y coordintes
  GRIDS(8)=1
  GRIDS(9)=1

! synch point in lat/lon coordinates
! GRIDS(10:11) were read from the subset coordinates above.

! variable reserved for future use
  GRIDS(12)=0.0

!-----------------------------------------------------------------------------

! write the packer configuration file 
  OPEN(KUNIT,FILE=TRIM(arlcfg_file))

! four character model label triggers grid stagger switch in HYSPLIT
  WRITE(KUNIT,'(A20,A4)')LABEL(1),'MER2'    ! no not change

! default grid number 99 (field not used)
  WRITE(KUNIT,'(A20,I4)') LABEL(2),99 

! vertical coordinate- 1:sigma  2:pressure  3:terrain  4:ecmwf-hybrid
  WRITE(KUNIT,'(A20,I4)') LABEL(3), 4   

! grid geolocation parameters and projection
  DO N=1,12
     WRITE(KUNIT,'(A20,F10.3)')LABEL(N+3),GRIDS(N)
  END DO

! grid dimensions
  WRITE(KUNIT,'(A20,I4)') LABEL(16),NXP
  WRITE(KUNIT,'(A20,I4)') LABEL(17),NYP
  WRITE(KUNIT,'(A20,I4)') LABEL(18),(NZP+1)

! upper level information
  DO K=1,(NZP+1)  
     WRITE(LABEL(1),'(A6,I2,A1)')'Level ',K,':'

     IF(K.EQ.1)THEN
        SIG=0.0     
        WRITE(KUNIT,'(A20,F6.4,I3,99(1X,A4))')LABEL(1),                 &
              SIG,NSFC,(VSFC(N),N=1,NSFC)
     ELSE
        SIG=LEVEL(K-1)
        IF(SIG.LT.1.0)THEN
           WRITE(KUNIT,'(A20,F6.5,I3,10(1X,A4))')LABEL(1),              &
                 SIG,N3DM,(V3DM(N),N=1,N3DM)
        ELSEIF(SIG.GE.1.AND.SIG.LT.10.0)THEN
           WRITE(KUNIT,'(A20,F6.4,I3,10(1X,A4))')LABEL(1),              &
                 SIG,N3DM,(V3DM(N),N=1,N3DM)
        ELSEIF(SIG.GE.10.AND.SIG.LT.100.0)THEN
           WRITE(KUNIT,'(A20,F6.3,I3,10(1X,A4))')LABEL(1),              &
                 SIG,N3DM,(V3DM(N),N=1,N3DM)
        ELSEIF(SIG.GE.100.AND.SIG.LT.1000.0)THEN
           WRITE(KUNIT,'(A20,F6.2,I3,10(1X,A4))')LABEL(1),              &
                 SIG,N3DM,(V3DM(N),N=1,N3DM)
        ELSEIF(SIG.GE.1000)THEN
           WRITE(KUNIT,'(A20,F6.1,I3,10(1X,A4))')LABEL(1),              &
                 SIG,N3DM,(V3DM(N),N=1,N3DM)
        END IF
     END IF

  END DO
  CLOSE (KUNIT)

END SUBROUTINE cfgrec
