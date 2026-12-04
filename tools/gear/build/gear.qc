$modelname "signalshock/signalshock_gear.mdl"
$cdmaterials "signalshock\gear\"
$surfaceprop "cloth"
$illumposition 0 0 40
$ambientboost
$bodygroup "belt"
{
	studio "belt.smd"
	blank
}
$bodygroup "vest"
{
	studio "vest.smd"
	blank
}
$bodygroup "holster"
{
	studio "holster.smd"
	blank
}
$bodygroup "thighpouch"
{
	studio "thighpouch.smd"
	blank
}
$bodygroup "backpack"
{
	studio "backpack.smd"
	studio "backpack_assault.smd"
	blank
}
$bodygroup "patch"
{
	studio "patch.smd"
	blank
}
$bodygroup "wristpad"
{
	studio "wristpad.smd"
	studio "wristpad_arc.smd"
	blank
}
$bodygroup "headwear"
{
	studio "cap.smd"
	studio "beret.smd"
	blank
}
$bodygroup "kamastraps"
{
	studio "kamastraps.smd"
	blank
}
$texturegroup "skinfamilies"
{
	{ "gear_wrist_screen" "gear_red_paint" }
	{ "gear_wrist_screen_red" "gear_black" }
}
$jigglebone "ss_gren_vest_R"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$jigglebone "ss_gren_vest_L"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$jigglebone "ss_gren_ruck_R"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$jigglebone "ss_gren_ruck_L"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$jigglebone "ss_gren_assault_R"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$jigglebone "ss_gren_assault_L"
{
	is_flexible
	{
		length 1.154
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}
}
$attachment "wrist_screen" "ValveBiped.Bip01_R_Forearm" 5.9000 -0.6233 -2.7868 rigid
$attachment "wrist_screen_aim" "ValveBiped.Bip01_R_Forearm" 5.9000 -1.4091 -6.3000 rigid
$attachment "wrist_screen_arc" "ValveBiped.Bip01_R_Forearm" 5.9000 -0.6504 -2.9076 rigid
$attachment "wrist_screen_arc_aim" "ValveBiped.Bip01_R_Forearm" 5.9000 -1.4361 -6.4209 rigid
$sequence "idle" "skeleton.smd" fps 30 loop
