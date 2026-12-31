# Change Log

All notable changes for the new implementation should be documented in this file.

## Unreleased

### Fixed
* Preserve microseconds when converting fractional seconds in ISO date/time
  strings and UTC offsets.

## 0.5.1 - 2021-09-11

### Added
* [`4bafb02`](https://github.com/vsajip/py-cfg-lib/commit/4bafb02)
  Add interpolation functionality.

### Changed
* [`ebe331b`](https://github.com/vsajip/py-cfg-lib/commit/ebe331b)
  Fix unreported bug in Tokenizer.push_back().

* [`5239a47`](https://github.com/vsajip/py-cfg-lib/commit/5239a47)
  Fix GH-2: ensure root and include path are preserved in included configuratons.

## 0.5.0.post0 - 2020-04-12
### Changed
- [`e7ecce6`](https://github.com/vsajip/py-cfg-lib/commit/e7ecce6)
  Improve error reporting.

## 0.5.0 - 2020-03-27
### Added
- [`6c3f8dc`](https://github.com/vsajip/py-cfg-lib/commit/6c3f8dc)
  Release new implementation.
