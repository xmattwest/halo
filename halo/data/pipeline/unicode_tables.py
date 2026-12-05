"""Unicode 16.0 codepoint class lookup table for Tekken pre-tokenization (0..0x10FFFF -> uint8)."""

from __future__ import annotations

import base64
import functools
import zlib

_COMPRESSED_TEKKEN_CATS_B85 = (
    "c-rmV31Xuv002<>jrRUG{*5ax2x^jM()T(u&7y*UfapjFy|4eizWxg<UyJwOqyB>`sr&wxln!Jw{CbQ*xUc$M-{X=Be)v2Y_"
    "VA)Q`IG-3^V6@@zqtRoZ=<TFH@9kBtQtb-zG`3G>iaVFk71pXI1S-dxAQ-J%5|}*`bf{dyQbdzZlx_7i}#cGqdL^9^3}Z9J&"
    "o#6{gmMQUWWc4Y0GQ-?=4xBtCGa+%Fs@^?iLDt-W_)|FY~1-L@9IP=h{(t_$QPl(^y><C)B9|8Ge4cKeO__ZTLFui8r3v-qL"
    "0a=k3MMLiO{7dfbEV_dRZ*dojhQO^H=v<RZA28R2Pr6opc!+T-$#^hF_rWR%;brsc<X>+-S}+T#1&<-@%4j^cW$_%(gT?>e0"
    ")8)4R~ZQj!%ItsSZX-c8)?@j`BZCJN(6PNQg&8GD0(mJfdzppnOk9FwQ3UU3A4}bU*`lRjhtJ_i-Yoal(^HSQTOf#==!Yq)Y"
    "@aOyAMx+bBUX{;9`cDV?wC1t&Uxy#>|FBPq^bhqS9zR=|(til2UpWk~x^LF~oFV;(Vm|JFld2_VK@VFfNdEQb@%~TY_ZtmE?"
    "V3veF*#=GUlx8S2tSM&usZ&l<^Goxzs(9@75-SqHB+TL4}Vz^%*%hAxpg)n!c<s?ERVVcQ6oM}|3xi+xZ11hjsC$HT%wqz_2"
    "qmo<wN{c6E|c-|Go}e;b%KLVWR`EC_>*`S=T0Tw^Z`*NcF%HP1LdpE9wV^S#^KP#r|Er%<riGFtw3&)GDqT+<EI6w-omsEbM"
    "Mq{b^J<aB9+?fz>>!(_Kf6XIQ*Hy8hL0!h`nXQi_E55Z$auLfEPzV%1X&$4PkNISZ@`_v)js{nj!(H1rUiCMVm!S;Lw>vE5l"
    "e*}jIZ!*`|ol^KH=x&__I+(yrPr+?P=I=0*Mr<8?h`z5E~%_GZ0ar%d4cWblzRXhqaACEq|Kl{tCnwcy8zj6OA4p)UtL2U}l"
    "XI(fvdbt04W&kKTfRsJH){)GHz6j{RcwaKcN9&)xgkE-Lj>RwPuUEID{hfB<%}Oja$k)WDkoB?g`RnHj#n-rw1ow#RQSbM2_"
    "3G@2kY?AnhH^NSkLC5R-14F7ep2fX>y>SP@jmqL+Y90G`)+%oe;=3c>5BY(`LD@tJ=uT#b+CF}E&m;jKi_MN-Tuaj@r?2@lk"
    "p5|7&#cOz;{<=qgxpItZWm!&4c!6?ozp1V7P#H+dR$7sBTBb%itgKeZebYB8PalqeA)sukeEV|ElS>ylS|SwLihVb{}f-IbO"
    "f3KQG%e-l-ZcJ^v5gI=A!VkBQ68O>Tg4efP<+-_2tO%xXu>XZh+1*>}FH(wCRMc=orFJ?jENcLT<y3%R9NdXMeHldqTd30^)"
    "vd-Z;g@}6qha^YZK_HeIPU-_Y2lm-9*0001ZFRuRp0000000000000000000000000koEHU3_bsLnf}X<rkOUkv**}M%ym13"
    "Y&83Dy}R_!;*Z&}?`Rg=W5sB>hqsG!QP<JL*tcl*>pq}*CyZ|P>}q4q?Ea(s%+}R?uIl0Q)UMr=w!Zay*z|wvR9cVoL^tE~t"
    "Jj_%J(~dgL=NxGV!fOhcD?LW)PEx1#N|65Vsd|zb86=jVv5np-Ctzxa{uc^&Mx*hTn#ne`u*e0@V9H4=2YHytM#k?{A%i*V|"
    "W(+l!I}q%^QO0cVhnaTe)_f@m;^k+k+j*xo{wV0000000000004lK3hpOAbt`WG000000002^0PZe%?VT*YbJtAT@T|V&M_u"
    "8F9#A-sdFcNQb^qs$_DeDQ#k}~fBjikdcYmLLl4>XS{i*skylwWao{t%-q*(>B_59Bl9FigZ0MoKUv98p%!`c2UWJ>Q_x4+x"
    "jUf}eKsg3kodU@xkdGr2PxPDV>lgWbI=4M&7xxo11KzW|3(nqug@pi&?;Yz9sJ@9$Nhca_{z?8&wzgnJG&_|2a)ruyL<}%vT"
    "?>PF)T?y0g2gFAo?poWCOW|Bgm~DB}E%5{E-|k`fhaz!bcjvz&WS*)&E>M`x>1OkI`x5%i?u1{`KK$<ZL$?F*^ZbW6AM1wH!"
    "-L_&G#5e0mdJM5dGmT^|9;lWHNK_k7xtUmF~1*^{vmt(@09;pfi5mrC(HlK`rjwRua4Uqzd2%-pryUF)cN6Z{*Yvp`}uCNr-"
    "~mYcNTP@fVG*hE@<b=UUu%4D0BCZmuP?_bCB+ru9L^>PTi0@TAPzoETxBq_A|VjyQMq}cEa5}iOtnd8}kDl-`&Ml;yo(aR@-"
    "wrpZ@FVjE0m9O+24bs8iXon_i(P;6C>4-aMfF>HD7{9hY<M)hfzc^FxLBbUWFkFGs!ZQ&){!?*2|W8=c(uU-dCq9xZVI<-PD"
    "Q?bto2CQS3HEhj|ER4$J=_@h#|NZ%$~IbRR@9(bse<F}u6{V^(V`vdY*xA)2EAL82Vc>13Wy3Y2;%3_i`$yrt)iSfffasB(j"
    "mx3O0evs?zXNp5q^UuyD!+shJ^?lRMM;9)X|Kju8aI%KDw-tNaUrvlz9Kx*Q+H7pExmL3*Dwa1nU;XEf-^}&Rl8b*EnG}}wa"
    "8d8S=!!?PDLkp}DLCXeD}b)kH6CQme)^Vdeymt_+cz#BAG7k)R^f#g!B<smSeM1<O!qnaQ*yky{|!Fn660@<&pz5m)<0TV00"
    "3TeJ?L_0)p-_h_FT8gTpE;O0002+`=|1ffk%}k00000008)H`<J!W&mr+V4gfyC{e%5GesW7CpEviQSRC8_-t%|MEdPVs^5&"
    "-~KD&=NPX(?<`r!IAeBSf?p74CumnP1GYs98*&grAGdTi?T{hL4kb@}K_4H*Cc0001d4&(p8XV-2AF8{if0RR9100000fPX-"
    "HtIKf9%k+}sn~CaN`mPpnzvVxEmly!Rhn)|+vb(kXWZ4;;eYt#C82|tPKmqf25j*;n{{6@IL#mLCg>6~%##i}`yy?!pMSZ?q"
    "v;XSkB8l+dsrflGb4zxeaAKXUaDHO<6T{H``Vr!F!Wc}r8cw(2DKUl@A-_(){FIX6Lb_QeVW*s?(>r8B{IoT1JGITbS3~?0{"
    "oh%C_w*!JVbNh|_Igb^+Q5@c&1k*d@t79+<oZ9PhdRRWZM*!F@3?+>{eCq1eWHvX%zIL9DSvK$G?()4o^g7<f4BVnh5XMQ0k"
    "s3*FCGse@&En8hx|vbu}~j9O{}V`Gg#klL!V$i-mC1v%J+Gp|NH%G@d+O{dYWql+BV~UVzX#7LOq=9)ZIUIx6HKs_*wgY{@>"
    "1{jqEf<Lj=R#_wcC0UvdBd@Ui_}X#szor@#RK0000000000000000000000000000000000000000000000002Ir;s6q0001"
    "hw7)QZV0;7s0001hXK}wC00000002PC^G<k|!Uq7ruhU0G{~bX44*&oF0Bkaz1^@s6JcK)z0000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000000000000000000000N~%({4sJI0000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000Lb|t8ABR?"
)


@functools.cache
def tekken_unicode_categories() -> bytes:
    """Return the 1,114,112-byte codepoint category table matching Rust tokenizers 0.23.1."""
    return zlib.decompress(base64.b85decode(_COMPRESSED_TEKKEN_CATS_B85))
