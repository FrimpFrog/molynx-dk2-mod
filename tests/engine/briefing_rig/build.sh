set -e; cd /home/claude/rig3; C=i686-w64-mingw32
$C-gcc -O1 -fno-builtin -w -c rt.c -o rt.o; $C-as imp.s -o imp.o
$C-ld -o patch.exe --image-base 0x20000000 -e _ctors --defsym __ZN3dk211CGuiManager19scaleAabb_2560_1920EPNS_4AABBES2_=0x52C630 --defsym __ZN3dk213MyDdSurfaceEx10updateDescEv=0x5B8150 --defsym __ZN3dk27CButton13getScreenAABBEPNS_4AABBE=0x528570 --defsym __ZN3dk27FontObj8setColorEPiPNS_5BgrafE=0x62C3C0 ../build/obj/map_page.cpp.o rt.o imp.o $($C-gcc -print-libgcc-file-name)
$C-nm patch.exe | grep -i "map_page" 
