target_sources(${kynema_sgf_lib_name} PRIVATE
ABLMesoForcingTemp.cpp BodyForce.cpp
HurricaneTempForcing.cpp
DragTempForcing.cpp
TemperatureFreeAtmosphereForcing.cpp
PerturbationForcing.cpp
  )

if(KYNEMA_SGF_ENABLE_EB)
  target_sources(${kynema_sgf_lib_name} PRIVATE EBDragTempForcing.cpp)
endif()
