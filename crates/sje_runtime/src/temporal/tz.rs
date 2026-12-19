//! Time zones without tzdata: the UTC time zone (with its IANA aliases), the
//! fixed-offset `Etc/GMT±N` zones, and offset time zones such as `+05:30`.

use super::math::{
    IsoDateTime, NS_PER_DAY, balance_date_time, check_iso_days_range, date_time_from_epoch_ns,
    is_valid_epoch_ns, range_error, utc_epoch_ns,
};
use super::parse;
use crate::error::JsResult;

/// Available named time zones: `(identifier, primary identifier, offset in minutes)`.
const NAMED_ZONES: &[(&str, &str, i32)] = &[
    ("UTC", "UTC", 0),
    ("Etc/UTC", "UTC", 0),
    ("Etc/GMT", "UTC", 0),
    ("GMT", "UTC", 0),
    ("Etc/UCT", "UTC", 0),
    ("UCT", "UTC", 0),
    ("Etc/Universal", "UTC", 0),
    ("Universal", "UTC", 0),
    ("Etc/Zulu", "UTC", 0),
    ("Zulu", "UTC", 0),
    ("Etc/Greenwich", "UTC", 0),
    ("Greenwich", "UTC", 0),
    ("Etc/GMT0", "UTC", 0),
    ("GMT0", "UTC", 0),
    ("Etc/GMT+0", "UTC", 0),
    ("Etc/GMT-0", "UTC", 0),
    ("GMT+0", "UTC", 0),
    ("GMT-0", "UTC", 0),
    ("Etc/GMT+1", "Etc/GMT+1", -60),
    ("Etc/GMT+2", "Etc/GMT+2", -120),
    ("Etc/GMT+3", "Etc/GMT+3", -180),
    ("Etc/GMT+4", "Etc/GMT+4", -240),
    ("Etc/GMT+5", "Etc/GMT+5", -300),
    ("Etc/GMT+6", "Etc/GMT+6", -360),
    ("Etc/GMT+7", "Etc/GMT+7", -420),
    ("Etc/GMT+8", "Etc/GMT+8", -480),
    ("Etc/GMT+9", "Etc/GMT+9", -540),
    ("Etc/GMT+10", "Etc/GMT+10", -600),
    ("Etc/GMT+11", "Etc/GMT+11", -660),
    ("Etc/GMT+12", "Etc/GMT+12", -720),
    ("Etc/GMT-1", "Etc/GMT-1", 60),
    ("Etc/GMT-2", "Etc/GMT-2", 120),
    ("Etc/GMT-3", "Etc/GMT-3", 180),
    ("Etc/GMT-4", "Etc/GMT-4", 240),
    ("Etc/GMT-5", "Etc/GMT-5", 300),
    ("Etc/GMT-6", "Etc/GMT-6", 360),
    ("Etc/GMT-7", "Etc/GMT-7", 420),
    ("Etc/GMT-8", "Etc/GMT-8", 480),
    ("Etc/GMT-9", "Etc/GMT-9", 540),
    ("Etc/GMT-10", "Etc/GMT-10", 600),
    ("Etc/GMT-11", "Etc/GMT-11", 660),
    ("Etc/GMT-12", "Etc/GMT-12", 720),
    ("Etc/GMT-13", "Etc/GMT-13", 780),
    ("Etc/GMT-14", "Etc/GMT-14", 840),
];

/// An available time zone identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeZone {
    /// An index into the table of available named time zones.
    Named(u16),
    /// An offset time zone, in minutes.
    Offset(i16),
}

impl TimeZone {
    pub const UTC: Self = Self::Named(0);

    /// `GetAvailableNamedTimeZoneIdentifier`.
    pub fn named(name: &str) -> Option<Self> {
        NAMED_ZONES
            .iter()
            .position(|(id, _, _)| id.eq_ignore_ascii_case(name))
            .map(|i| Self::Named(i as u16))
    }

    /// The identifier in normalized format.
    pub fn id(&self) -> String {
        match *self {
            Self::Named(i) => NAMED_ZONES[i as usize].0.to_owned(),
            Self::Offset(m) => format_offset_minutes(i32::from(m)),
        }
    }

    fn offset_minutes(&self) -> i32 {
        match *self {
            Self::Named(i) => NAMED_ZONES[i as usize].2,
            Self::Offset(m) => i32::from(m),
        }
    }

    /// `GetOffsetNanosecondsFor`.
    pub fn offset_ns(&self, _epoch_ns: i128) -> i128 {
        i128::from(self.offset_minutes()) * 60_000_000_000
    }

    /// `GetISODateTimeFor`.
    pub fn date_time_for(&self, epoch_ns: i128) -> IsoDateTime {
        date_time_from_epoch_ns(epoch_ns + self.offset_ns(epoch_ns))
    }

    /// `GetEpochNanosecondsFor` (every supported zone has exactly one
    /// possible exact time for each wall-clock time, so disambiguation never
    /// applies).
    pub fn epoch_ns_for(&self, dt: IsoDateTime) -> JsResult<i128> {
        let offset = self.offset_ns(0);
        let balanced = balance_date_time(dt, -offset);
        check_iso_days_range(balanced.date)?;
        let ns = utc_epoch_ns(dt) - offset;
        if !is_valid_epoch_ns(ns) {
            return range_error("date-time outside of the supported range");
        }
        Ok(ns)
    }

    /// `TimeZoneEquals`.
    pub fn equals(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Named(a), Self::Named(b)) => {
                NAMED_ZONES[a as usize].1 == NAMED_ZONES[b as usize].1
            }
            (Self::Offset(a), Self::Offset(b)) => a == b,
            _ => false,
        }
    }

    /// `ToTemporalTimeZoneIdentifier` for a string.
    pub fn from_string(s: &str) -> JsResult<Self> {
        match parse::parse_time_zone_string(s)? {
            parse::TimeZoneId::Offset(minutes) => Ok(Self::Offset(minutes as i16)),
            parse::TimeZoneId::Name(name) => match Self::named(&name) {
                Some(tz) => Ok(tz),
                None => range_error("unsupported time zone"),
            },
        }
    }

    /// `ToTemporalTimeZoneIdentifier` for a time zone annotation.
    pub fn from_identifier(s: &str) -> JsResult<Self> {
        match parse::parse_time_zone_identifier(s) {
            Some(parse::TimeZoneId::Offset(minutes)) => Ok(Self::Offset(minutes as i16)),
            Some(parse::TimeZoneId::Name(name)) => match Self::named(&name) {
                Some(tz) => Ok(tz),
                None => range_error("unsupported time zone"),
            },
            None => range_error("invalid time zone"),
        }
    }
}

/// `FormatOffsetTimeZoneIdentifier`.
pub fn format_offset_minutes(minutes: i32) -> String {
    let sign = if minutes >= 0 { '+' } else { '-' };
    let abs = minutes.abs();
    format!("{sign}{:02}:{:02}", abs / 60, abs % 60)
}

/// `FormatUTCOffsetNanoseconds`.
pub fn format_offset_ns(ns: i128) -> String {
    let sign = if ns >= 0 { '+' } else { '-' };
    let abs = ns.abs();
    let hour = abs / 3_600_000_000_000;
    let minute = abs / 60_000_000_000 % 60;
    let second = abs / 1_000_000_000 % 60;
    let sub = abs % 1_000_000_000;
    if second == 0 && sub == 0 {
        return format!("{sign}{hour:02}:{minute:02}");
    }
    let mut s = format!("{sign}{hour:02}:{minute:02}:{second:02}");
    if sub != 0 {
        let frac = format!("{sub:09}");
        s.push('.');
        s.push_str(frac.trim_end_matches('0'));
    }
    s
}

/// `FormatDateTimeUTCOffsetRounded`.
pub fn format_offset_rounded(ns: i128) -> String {
    let rounded =
        super::math::round_to_increment(ns, 60_000_000_000, super::math::RoundingMode::HalfExpand);
    format_offset_minutes((rounded / 60_000_000_000) as i32)
}

/// Whether `ns` is a valid UTC offset (strictly inside one day).
pub fn is_valid_offset_ns(ns: i128) -> bool {
    ns.abs() < NS_PER_DAY
}
