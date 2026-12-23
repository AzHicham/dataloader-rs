//! TLS setup shared by the network datasets: the bundled Mozilla roots instead of the system
//! store, so that the same certificates are trusted everywhere the crate (or the Python wheel)
//! runs. reqwest brings rustls and its aws-lc provider.

use std::result::Result as StdResult;

use crate::error::{Error, Result};

/// The bundled Mozilla root certificates, each made by `from_der`.
pub(crate) fn mozilla_roots<C, E>(from_der: impl Fn(&[u8]) -> StdResult<C, E>) -> Result<Vec<C>>
where
    E: Into<Error>,
{
    webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .map(|der| from_der(der).map_err(Into::into))
        .collect()
}
