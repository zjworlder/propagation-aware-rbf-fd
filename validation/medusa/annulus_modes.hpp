#pragma once
#include <cmath>
#include <stdexcept>
namespace annulus_modes {
inline double checked_radius(double x,double y,double c6,double c7) {
  const double r=std::hypot(x,y);
  if (!std::isfinite(r) || !std::isfinite(c6) || !std::isfinite(c7) || r < 0.3-2e-12 || r > 1.0+2e-12)
    throw std::domain_error("nonfinite or outside annulus");
  return r;
}
inline double truth(double x,double y,double c6,double c7) {
  const double r=checked_radius(x,y,c6,c7), theta=std::atan2(y,x);
  const double result=(r-0.3)*(1.0-r)*(c6*std::cos(6*theta)+c7*std::cos(7*theta));
  if (!std::isfinite(result)) throw std::domain_error("nonfinite truth");
  return result;
}
inline double forcing(double x,double y,double c6,double c7) {
  const double r=checked_radius(x,y,c6,c7), theta=std::atan2(y,x);
  const auto mode=[&](int n) {const double n2=double(n*n); return ((4-n2)+(n2-1)*1.3/r-n2*.3/(r*r))*std::cos(n*theta);};
  const double result=c6*mode(6)+c7*mode(7);
  if (!std::isfinite(result)) throw std::domain_error("nonfinite forcing");
  return result;
}
}
