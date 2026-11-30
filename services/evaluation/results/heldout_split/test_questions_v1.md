# CLASP · Fixed test questions (v1)

305 next-line questions from the held-out 10% of six clients. Held-out manifest `7a7e21d6d609bb89…`. 
The model sees the code above the line (last 512 tokens; only the last 8 lines shown here) and must write the answer line.

### Q1 · web/client-flask · `src/flask/config.py` line 4
```python
from __future__ import annotations

import errno
```
**Answer line:** `import json`

### Q2 · web/client-flask · `src/flask/config.py` line 14
```python
import types
import typing as t

from werkzeug.utils import import_string

if t.TYPE_CHECKING:
    import typing_extensions as te

```
**Answer line:** `from .sansio.app import App`

### Q3 · web/client-flask · `src/flask/config.py` line 26
```python


class ConfigAttribute(t.Generic[T]):
    """Makes an attribute forward to the config"""

    def __init__(
        self, name: str, get_converter: t.Callable[[t.Any], T] | None = None
    ) -> None:
```
**Answer line:** `self.__name__ = name`

### Q4 · web/client-flask · `src/flask/config.py` line 36
```python

    @t.overload
    def __get__(self, obj: None, owner: None) -> te.Self: ...

    @t.overload
    def __get__(self, obj: App, owner: type[App]) -> T: ...

    def __get__(self, obj: App | None, owner: type[App] | None = None) -> T | te.Self:
```
**Answer line:** `if obj is None:`

### Q5 · web/client-flask · `src/flask/config.py` line 47
```python
        rv = obj.config[self.__name__]

        if self.get_converter is not None:
            rv = self.get_converter(rv)

        return rv  # type: ignore[no-any-return]

    def __set__(self, obj: App, value: t.Any) -> None:
```
**Answer line:** `obj.config[self.__name__] = value`

### Q6 · web/client-flask · `src/flask/config.py` line 59
```python
    """Works exactly like a dict but provides ways to fill it from files
    or special dictionaries.  There are two common patterns to populate the
    config.

    Either you can fill the config from a config file::

        app.config.from_pyfile('yourconfig.cfg')

```
**Answer line:** `Or alternatively you can define the configuration options in the`

### Q7 · web/client-flask · `src/flask/config.py` line 67
```python
    Or alternatively you can define the configuration options in the
    module that calls :meth:`from_object` or provide an import path to
    a module that should be loaded.  It is also possible to tell it to
    use the same module and with that provide the configuration values
    just before the call::

        DEBUG = True
        SECRET_KEY = 'development key'
```
**Answer line:** `app.config.from_object(__name__)`

### Q8 · web/client-flask · `src/flask/config.py` line 76
```python

    In both cases (loading from any Python file or loading from modules),
    only uppercase keys are added to the config.  This makes it possible to use
    lowercase values in the config file for temporary values that are not added
    to the config or to define the config keys in the same file that implements
    the application.

    Probably the most interesting way to load configurations is from an
```
**Answer line:** `environment variable pointing to a file::`

### Q9 · web/client-flask · `src/flask/config.py` line 88
```python
    In this case before launching the application you have to set this
    environment variable to the file you want to use.  On Linux and OS X
    use the export statement::

        export YOURAPPLICATION_SETTINGS='/path/to/config/file'

    On windows use `set` instead.

```
**Answer line:** `:param root_path: path to which files are read relative from.  When the`

### Q10 · web/client-flask · `src/flask/config.py` line 97
```python
                      config object is created by the application, this is
                      the application's :attr:`~flask.Flask.root_path`.
    :param defaults: an optional dictionary of default values
    """

    def __init__(
        self,
        root_path: str | os.PathLike[str],
```
**Answer line:** `defaults: dict[str, t.Any] | None = None,`

### Q11 · web/client-flask · `src/flask/config.py` line 105
```python
        defaults: dict[str, t.Any] | None = None,
    ) -> None:
        super().__init__(defaults or {})
        self.root_path = root_path

    def from_envvar(self, variable_name: str, silent: bool = False) -> bool:
        """Loads a configuration from an environment variable pointing to
        a configuration file.  This is basically just a shortcut with nicer
```
**Answer line:** `error messages for this line of code::`

### Q12 · web/client-flask · `src/flask/config.py` line 115
```python
            app.config.from_pyfile(os.environ['YOURAPPLICATION_SETTINGS'])

        :param variable_name: name of the environment variable
        :param silent: set to ``True`` if you want silent failure for missing
                       files.
        :return: ``True`` if the file was loaded successfully.
        """
        rv = os.environ.get(variable_name)
```
**Answer line:** `if not rv:`

### Q13 · web/client-flask · `src/flask/config.py` line 122
```python
        rv = os.environ.get(variable_name)
        if not rv:
            if silent:
                return False
            raise RuntimeError(
                f"The environment variable {variable_name!r} is not set"
                " and as such configuration could not be loaded. Set"
                " this variable and make it point to a configuration"
```
**Answer line:** `" file"`

### Q14 · web/client-flask · `src/flask/config.py` line 131
```python
            )
        return self.from_pyfile(rv, silent=silent)

    def from_prefixed_env(
        self, prefix: str = "FLASK", *, loads: t.Callable[[str], t.Any] = json.loads
    ) -> bool:
        """Load any environment variables that start with ``FLASK_``,
        dropping the prefix from the env key for the config key. Values
```
**Answer line:** `are passed through a loading function to attempt to convert them`

### Q15 · web/client-flask · `src/flask/config.py` line 141
```python

        Keys are loaded in :func:`sorted` order.

        The default loading function attempts to parse values as any
        valid JSON type, including dicts and lists.

        Specific items in nested dicts can be set by separating the
        keys with double underscores (``__``). If an intermediate key
```
**Answer line:** `doesn't exist, it will be initialized to an empty dict.`

### Q16 · web/client-flask · `src/flask/config.py` line 150
```python

        :param prefix: Load env vars that start with this prefix,
            separated with an underscore (``_``).
        :param loads: Pass each string value to this function and use
            the returned value as the config value. If any error is
            raised it is ignored and the value remains a string. The
            default is :func:`json.loads`.

```
**Answer line:** `.. versionadded:: 2.1`

### Q17 · web/client-flask · `src/flask/config.py` line 161
```python
        len_prefix = len(prefix)

        for key in sorted(os.environ):
            if not key.startswith(prefix):
                continue

            value = os.environ[key]

```
**Answer line:** `try:`

### Q18 · web/client-flask · `src/flask/config.py` line 173
```python
                pass

            # Change to key.removeprefix(prefix) on Python >= 3.9.
            key = key[len_prefix:]

            if "__" not in key:
                # A non-nested key, set directly.
                self[key] = value
```
**Answer line:** `continue`

### Q19 · web/client-flask · `src/flask/config.py` line 186
```python

            for part in parts:
                # If an intermediate dict does not exist, create it.
                if part not in current:
                    current[part] = {}

                current = current[part]

```
**Answer line:** `current[tail] = value`

### Q20 · web/client-flask · `src/flask/config.py` line 195
```python

        return True

    def from_pyfile(
        self, filename: str | os.PathLike[str], silent: bool = False
    ) -> bool:
        """Updates the values in the config from a Python file.  This function
        behaves as if the file was imported as module with the
```
**Answer line:** `:meth:`from_object` function.`

### Q21 · web/client-flask · `src/flask/config.py` line 204
```python

        :param filename: the filename of the config.  This can either be an
                         absolute filename or a filename relative to the
                         root path.
        :param silent: set to ``True`` if you want silent failure for missing
                       files.
        :return: ``True`` if the file was loaded successfully.

```
**Answer line:** `.. versionadded:: 0.7`

### Q22 · web/client-flask · `src/flask/config.py` line 212
```python
        .. versionadded:: 0.7
           `silent` parameter.
        """
        filename = os.path.join(self.root_path, filename)
        d = types.ModuleType("config")
        d.__file__ = filename
        try:
            with open(filename, mode="rb") as config_file:
```
**Answer line:** `exec(compile(config_file.read(), filename, "exec"), d.__dict__)`

### Q23 · web/client-flask · `src/flask/config.py` line 219
```python
            with open(filename, mode="rb") as config_file:
                exec(compile(config_file.read(), filename, "exec"), d.__dict__)
        except OSError as e:
            if silent and e.errno in (errno.ENOENT, errno.EISDIR, errno.ENOTDIR):
                return False
            e.strerror = f"Unable to load configuration file ({e.strerror})"
            raise
        self.from_object(d)
```
**Answer line:** `return True`

### Q24 · web/client-flask · `src/flask/config.py` line 229
```python
    def from_object(self, obj: object | str) -> None:
        """Updates the values from the given object.  An object can be of one
        of the following two types:

        -   a string: in this case the object with that name will be imported
        -   an actual object reference: that object is used directly

        Objects are usually either modules or classes. :meth:`from_object`
```
**Answer line:** `loads only the uppercase attributes of the module/class. A ``dict```

### Q25 · web/client-flask · `src/flask/config.py` line 239
```python
        ``dict`` are not attributes of the ``dict`` class.

        Example of module-based configuration::

            app.config.from_object('yourapplication.default_config')
            from yourapplication import default_config
            app.config.from_object(default_config)

```
**Answer line:** `Nothing is done to the object before loading. If the object is a`

### Q26 · web/client-flask · `src/flask/config.py` line 248
```python
        class and has ``@property`` attributes, it needs to be
        instantiated before being passed to this method.

        You should not use this function to load the actual configuration but
        rather configuration defaults.  The actual config should be loaded
        with :meth:`from_pyfile` and ideally from a location not within the
        package because the package might be installed system wide.

```
**Answer line:** `See :ref:`config-dev-prod` for an example of class-based configuration`

### Q27 · web/client-flask · `src/flask/config.py` line 257
```python
        using :meth:`from_object`.

        :param obj: an import name or object
        """
        if isinstance(obj, str):
            obj = import_string(obj)
        for key in dir(obj):
            if key.isupper():
```
**Answer line:** `self[key] = getattr(obj, key)`

### Q28 · web/client-flask · `src/flask/config.py` line 265
```python
                self[key] = getattr(obj, key)

    def from_file(
        self,
        filename: str | os.PathLike[str],
        load: t.Callable[[t.IO[t.Any]], t.Mapping[str, t.Any]],
        silent: bool = False,
        text: bool = True,
```
**Answer line:** `) -> bool:`

### Q29 · web/client-flask · `src/flask/config.py` line 275
```python
        using the ``load`` parameter. The loaded data is passed to the
        :meth:`from_mapping` method.

        .. code-block:: python

            import json
            app.config.from_file("config.json", load=json.load)

```
**Answer line:** `import tomllib`

### Q30 · web/client-flask · `src/flask/config.py` line 283
```python
            import tomllib
            app.config.from_file("config.toml", load=tomllib.load, text=False)

        :param filename: The path to the data file. This can be an
            absolute path or relative to the config root path.
        :param load: A callable that takes a file handle and returns a
            mapping of loaded data from the file.
        :type load: ``Callable[[Reader], Mapping]`` where ``Reader``
```
**Answer line:** `implements a ``read`` method.`

### Q31 · web/client-flask · `src/flask/config.py` line 293
```python
        :param text: Open the file in text or binary mode.
        :return: ``True`` if the file was loaded successfully.

        .. versionchanged:: 2.3
            The ``text`` parameter was added.

        .. versionadded:: 2.0
        """
```
**Answer line:** `filename = os.path.join(self.root_path, filename)`

### Q32 · web/client-flask · `src/flask/config.py` line 302
```python

        try:
            with open(filename, "r" if text else "rb") as f:
                obj = load(f)
        except OSError as e:
            if silent and e.errno in (errno.ENOENT, errno.EISDIR):
                return False

```
**Answer line:** `e.strerror = f"Unable to load configuration file ({e.strerror})"`

### Q33 · web/client-flask · `src/flask/config.py` line 311
```python
            raise

        return self.from_mapping(obj)

    def from_mapping(
        self, mapping: t.Mapping[str, t.Any] | None = None, **kwargs: t.Any
    ) -> bool:
        """Updates the config like :meth:`update` ignoring items with
```
**Answer line:** `non-upper keys.`

### Q34 · web/client-flask · `src/flask/config.py` line 321
```python
        :return: Always returns ``True``.

        .. versionadded:: 0.11
        """
        mappings: dict[str, t.Any] = {}
        if mapping is not None:
            mappings.update(mapping)
        mappings.update(kwargs)
```
**Answer line:** `for key, value in mappings.items():`

### Q35 · web/client-flask · `src/flask/config.py` line 329
```python
        for key, value in mappings.items():
            if key.isupper():
                self[key] = value
        return True

    def get_namespace(
        self, namespace: str, lowercase: bool = True, trim_namespace: bool = True
    ) -> dict[str, t.Any]:
```
**Answer line:** `"""Returns a dictionary containing a subset of configuration options`

### Q36 · web/client-flask · `src/flask/config.py` line 340
```python
            app.config['IMAGE_STORE_TYPE'] = 'fs'
            app.config['IMAGE_STORE_PATH'] = '/var/app/images'
            app.config['IMAGE_STORE_BASE_URL'] = 'http://img.website.com'
            image_store_config = app.config.get_namespace('IMAGE_STORE_')

        The resulting dictionary `image_store_config` would look like::

            {
```
**Answer line:** `'type': 'fs',`

### Q37 · web/client-flask · `src/flask/config.py` line 350
```python
                'base_url': 'http://img.website.com'
            }

        This is often useful when configuration options map directly to
        keyword arguments in functions or class constructors.

        :param namespace: a configuration namespace
        :param lowercase: a flag indicating if the keys of the resulting
```
**Answer line:** `dictionary should be lowercase`

### Q38 · web/client-flask · `src/flask/config.py` line 359
```python
        :param trim_namespace: a flag indicating if the keys of the resulting
                          dictionary should not include the namespace

        .. versionadded:: 0.11
        """
        rv = {}
        for k, v in self.items():
            if not k.startswith(namespace):
```
**Answer line:** `continue`

### Q39 · web/client-flask · `src/flask/config.py` line 366
```python
            if not k.startswith(namespace):
                continue
            if trim_namespace:
                key = k[len(namespace) :]
            else:
                key = k
            if lowercase:
                key = key.lower()
```
**Answer line:** `rv[key] = v`

### Q40 · web/client-flask · `src/flask/sansio/blueprints.py` line 4
```python
from __future__ import annotations

import os
```
**Answer line:** `import typing as t`

### Q41 · web/client-flask · `src/flask/sansio/blueprints.py` line 12
```python
import typing as t
from collections import defaultdict
from functools import update_wrapper

from .. import typing as ft
from .scaffold import _endpoint_from_view_func
from .scaffold import _sentinel
from .scaffold import Scaffold
```
**Answer line:** `from .scaffold import setupmethod`

### Q42 · web/client-flask · `src/flask/sansio/blueprints.py` line 21
```python

if t.TYPE_CHECKING:  # pragma: no cover
    from .app import App

DeferredSetupFunction = t.Callable[["BlueprintSetupState"], None]
T_after_request = t.TypeVar("T_after_request", bound=ft.AfterRequestCallable[t.Any])
T_before_request = t.TypeVar("T_before_request", bound=ft.BeforeRequestCallable)
T_error_handler = t.TypeVar("T_error_handler", bound=ft.ErrorHandlerCallable)
```
**Answer line:** `T_teardown = t.TypeVar("T_teardown", bound=ft.TeardownCallable)`

### Q43 · web/client-flask · `src/flask/sansio/blueprints.py` line 29
```python
T_teardown = t.TypeVar("T_teardown", bound=ft.TeardownCallable)
T_template_context_processor = t.TypeVar(
    "T_template_context_processor", bound=ft.TemplateContextProcessorCallable
)
T_template_filter = t.TypeVar("T_template_filter", bound=ft.TemplateFilterCallable)
T_template_global = t.TypeVar("T_template_global", bound=ft.TemplateGlobalCallable)
T_template_test = t.TypeVar("T_template_test", bound=ft.TemplateTestCallable)
T_url_defaults = t.TypeVar("T_url_defaults", bound=ft.URLDefaultCallable)
```
**Answer line:** `T_url_value_preprocessor = t.TypeVar(`

### Q44 · web/client-flask · `src/flask/sansio/blueprints.py` line 41
```python

class BlueprintSetupState:
    """Temporary holder object for registering a blueprint with the
    application.  An instance of this class is created by the
    :meth:`~flask.Blueprint.make_setup_state` method and later passed
    to all register callback functions.
    """

```
**Answer line:** `def __init__(`

### Q45 · web/client-flask · `src/flask/sansio/blueprints.py` line 49
```python
    def __init__(
        self,
        blueprint: Blueprint,
        app: App,
        options: t.Any,
        first_registration: bool,
    ) -> None:
        #: a reference to the current application
```
**Answer line:** `self.app = app`

### Q46 · web/client-flask · `src/flask/sansio/blueprints.py` line 70
```python
        self.first_registration = first_registration

        subdomain = self.options.get("subdomain")
        if subdomain is None:
            subdomain = self.blueprint.subdomain

        #: The subdomain that the blueprint should be active for, ``None``
        #: otherwise.
```
**Answer line:** `self.subdomain = subdomain`

### Q47 · web/client-flask · `src/flask/sansio/blueprints.py` line 84
```python
        #: blueprint.
        self.url_prefix = url_prefix

        self.name = self.options.get("name", blueprint.name)
        self.name_prefix = self.options.get("name_prefix", "")

        #: A dictionary with URL defaults that is added to each and every
        #: URL that was defined with the blueprint.
```
**Answer line:** `self.url_defaults = dict(self.blueprint.url_values_defaults)`

### Q48 · web/client-flask · `src/flask/sansio/blueprints.py` line 92
```python
        self.url_defaults = dict(self.blueprint.url_values_defaults)
        self.url_defaults.update(self.options.get("url_defaults", ()))

    def add_url_rule(
        self,
        rule: str,
        endpoint: str | None = None,
        view_func: ft.RouteCallable | None = None,
```
**Answer line:** `**options: t.Any,`

### Q49 · web/client-flask · `src/flask/sansio/blueprints.py` line 100
```python
        **options: t.Any,
    ) -> None:
        """A helper method to register a rule (and optionally a view function)
        to the application.  The endpoint is automatically prefixed with the
        blueprint's name.
        """
        if self.url_prefix is not None:
            if rule:
```
**Answer line:** `rule = "/".join((self.url_prefix.rstrip("/"), rule.lstrip("/")))`

### Q50 · web/client-flask · `src/flask/sansio/blueprints.py` line 107
```python
            if rule:
                rule = "/".join((self.url_prefix.rstrip("/"), rule.lstrip("/")))
            else:
                rule = self.url_prefix
        options.setdefault("subdomain", self.subdomain)
        if endpoint is None:
            endpoint = _endpoint_from_view_func(view_func)  # type: ignore
        defaults = self.url_defaults
```
**Answer line:** `if "defaults" in options:`

### Q51 · web/client-flask · `src/flask/sansio/blueprints.py` line 115
```python
        if "defaults" in options:
            defaults = dict(defaults, **options.pop("defaults"))

        self.app.add_url_rule(
            rule,
            f"{self.name_prefix}.{self.name}.{endpoint}".lstrip("."),
            view_func,
            defaults=defaults,
```
**Answer line:** `**options,`

### Q52 · web/client-flask · `src/flask/sansio/blueprints.py` line 126
```python

class Blueprint(Scaffold):
    """Represents a blueprint, a collection of routes and other
    app-related functions that can be registered on a real application
    later.

    A blueprint is an object that allows defining application functions
    without requiring an application object ahead of time. It uses the
```
**Answer line:** `same decorators as :class:`~flask.Flask`, but defers the need for an`

### Q53 · web/client-flask · `src/flask/sansio/blueprints.py` line 136
```python

    Decorating a function with a blueprint creates a deferred function
    that is called with :class:`~flask.blueprints.BlueprintSetupState`
    when the blueprint is registered on an application.

    See :doc:`/blueprints` for more information.

    :param name: The name of the blueprint. Will be prepended to each
```
**Answer line:** `endpoint name.`

### Q54 · web/client-flask · `src/flask/sansio/blueprints.py` line 143
```python
    :param name: The name of the blueprint. Will be prepended to each
        endpoint name.
    :param import_name: The name of the blueprint package, usually
        ``__name__``. This helps locate the ``root_path`` for the
        blueprint.
    :param static_folder: A folder with static files that should be
        served by the blueprint's static route. The path is relative to
        the blueprint's root path. Blueprint static files are disabled
```
**Answer line:** `by default.`

### Q55 · web/client-flask · `src/flask/sansio/blueprints.py` line 150
```python
        the blueprint's root path. Blueprint static files are disabled
        by default.
    :param static_url_path: The url to serve static files from.
        Defaults to ``static_folder``. If the blueprint does not have
        a ``url_prefix``, the app's static route will take precedence,
        and the blueprint's static files won't be accessible.
    :param template_folder: A folder with templates that should be added
        to the app's template search path. The path is relative to the
```
**Answer line:** `blueprint's root path. Blueprint templates are disabled by`

### Q56 · web/client-flask · `src/flask/sansio/blueprints.py` line 157
```python
        to the app's template search path. The path is relative to the
        blueprint's root path. Blueprint templates are disabled by
        default. Blueprint templates have a lower precedence than those
        in the app's templates folder.
    :param url_prefix: A path to prepend to all of the blueprint's URLs,
        to make them distinct from the rest of the app's routes.
    :param subdomain: A subdomain that blueprint routes will match on by
        default.
```
**Answer line:** `:param url_defaults: A dict of default values that blueprint routes`

### Q57 · web/client-flask · `src/flask/sansio/blueprints.py` line 165
```python
    :param url_defaults: A dict of default values that blueprint routes
        will receive by default.
    :param root_path: By default, the blueprint will automatically set
        this based on ``import_name``. In certain situations this
        automatic detection can fail, so the path can be specified
        manually instead.

    .. versionchanged:: 1.1.0
```
**Answer line:** `Blueprints have a ``cli`` group to register nested CLI commands.`

### Q58 · web/client-flask · `src/flask/sansio/blueprints.py` line 176
```python

    .. versionadded:: 0.7
    """

    _got_registered_once = False

    def __init__(
        self,
```
**Answer line:** `name: str,`

### Q59 · web/client-flask · `src/flask/sansio/blueprints.py` line 183
```python
        self,
        name: str,
        import_name: str,
        static_folder: str | os.PathLike[str] | None = None,
        static_url_path: str | None = None,
        template_folder: str | os.PathLike[str] | None = None,
        url_prefix: str | None = None,
        subdomain: str | None = None,
```
**Answer line:** `url_defaults: dict[str, t.Any] | None = None,`

### Q60 · web/client-flask · `src/flask/sansio/blueprints.py` line 191
```python
        url_defaults: dict[str, t.Any] | None = None,
        root_path: str | None = None,
        cli_group: str | None = _sentinel,  # type: ignore[assignment]
    ):
        super().__init__(
            import_name=import_name,
            static_folder=static_folder,
            static_url_path=static_url_path,
```
**Answer line:** `template_folder=template_folder,`

### Q61 · web/client-requests · `src/requests/hooks.py` line 5
```python
"""
requests.hooks
~~~~~~~~~~~~~~

```
**Answer line:** `This module provides the capabilities for the Requests hooks system.`

### Q62 · web/client-requests · `src/requests/hooks.py` line 22
```python

def default_hooks():
    return {event: [] for event in HOOKS}


# TODO: response is the only one


```
**Answer line:** `def dispatch_hook(key, hooks, hook_data, **kwargs):`

### Q63 · web/client-requests · `src/requests/hooks.py` line 29
```python

def dispatch_hook(key, hooks, hook_data, **kwargs):
    """Dispatches a hook dictionary on a given piece of data."""
    hooks = hooks or {}
    hooks = hooks.get(key)
    if hooks:
        if hasattr(hooks, "__call__"):
            hooks = [hooks]
```
**Answer line:** `for hook in hooks:`

### Q64 · web/client-requests · `src/requests/packages.py` line 8
```python
import sys

from .compat import chardet

# This code exists for backwards compatibility reasons.
# I don't like it either. Just look the other way. :)

```
**Answer line:** `for package in ("urllib3", "idna"):`

### Q65 · web/client-requests · `src/requests/packages.py` line 18
```python
    # This traversal is apparently necessary such that the identities are
    # preserved (requests.packages.urllib3.* is urllib3.*)
    for mod in list(sys.modules):
        if mod == package or mod.startswith(f"{package}."):
            sys.modules[f"requests.packages.{mod}"] = sys.modules[mod]

if chardet is not None:
    target = chardet.__name__
```
**Answer line:** `for mod in list(sys.modules):`

### Q66 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 4
```python
from __future__ import annotations

import codecs
```
**Answer line:** `import re`

### Q67 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 15
```python


class Accept(ImmutableList):
    """An :class:`Accept` object is just a list subclass for lists of
    ``(value, quality)`` tuples.  It is automatically sorted by specificity
    and quality.

    All :class:`Accept` objects work similar to a list but provide extra
```
**Answer line:** `functionality for working with the data.  Containment checks are`

### Q68 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 23
```python
    functionality for working with the data.  Containment checks are
    normalized to the rules of that header:

    >>> a = CharsetAccept([('ISO-8859-1', 1), ('utf-8', 0.7)])
    >>> a.best
    'ISO-8859-1'
    >>> 'iso-8859-1' in a
    True
```
**Answer line:** `>>> 'UTF8' in a`

### Q69 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 35
```python

    To get the quality for an item you can use normal item lookup:

    >>> print a['utf-8']
    0.7
    >>> a['utf7']
    0

```
**Answer line:** `.. versionchanged:: 0.5`

### Q70 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 46
```python
    .. versionchanged:: 1.0.0
       :class:`Accept` internal values are no longer ordered
       alphabetically for equal quality tags. Instead the initial
       order is preserved.

    """

    def __init__(self, values=()):
```
**Answer line:** `if values is None:`

### Q71 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 53
```python
    def __init__(self, values=()):
        if values is None:
            list.__init__(self)
            self.provided = False
        elif isinstance(values, Accept):
            self.provided = values.provided
            list.__init__(self, values)
        else:
```
**Answer line:** `self.provided = True`

### Q72 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 63
```python
                values, key=lambda x: (self._specificity(x[0]), x[1]), reverse=True
            )
            list.__init__(self, values)

    def _specificity(self, value):
        """Returns a tuple describing the value's specificity."""
        return (value != "*",)

```
**Answer line:** `def _value_matches(self, value, item):`

### Q73 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 72
```python
        """Check if a value matches a given accept item."""
        return item == "*" or item.lower() == value.lower()

    def __getitem__(self, key):
        """Besides index lookup (getting item n) you can also pass it a string
        to get the quality for the item.  If the item is not in the list, the
        returned quality is ``0``.
        """
```
**Answer line:** `if isinstance(key, str):`

### Q74 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 81
```python
            return self.quality(key)
        return list.__getitem__(self, key)

    def quality(self, key):
        """Returns the quality of the key.

        .. versionadded:: 0.6
           In previous versions you had to use the item-lookup syntax
```
**Answer line:** `(eg: ``obj[key]`` instead of ``obj.quality(key)``)`

### Q75 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 90
```python
        """
        for item, quality in self:
            if self._value_matches(key, item):
                return quality
        return 0

    def __contains__(self, value):
        for item, _quality in self:
```
**Answer line:** `if self._value_matches(value, item):`

### Q76 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 99
```python
                return True
        return False

    def __repr__(self):
        pairs_str = ", ".join(f"({x!r}, {y})" for x, y in self)
        return f"{type(self).__name__}([{pairs_str}])"

    def index(self, key):
```
**Answer line:** `"""Get the position of an entry or raise :exc:`ValueError`.`

### Q77 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 109
```python
        :param key: The key to be looked up.

        .. versionchanged:: 0.5
           This used to raise :exc:`IndexError`, which was inconsistent
           with the list API.
        """
        if isinstance(key, str):
            for idx, (item, _quality) in enumerate(self):
```
**Answer line:** `if self._value_matches(key, item):`

### Q78 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 119
```python
            raise ValueError(key)
        return list.index(self, key)

    def find(self, key):
        """Get the position of an entry or return -1.

        :param key: The key to be looked up.
        """
```
**Answer line:** `try:`

### Q79 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 127
```python
        try:
            return self.index(key)
        except ValueError:
            return -1

    def values(self):
        """Iterate over all values."""
        for item in self:
```
**Answer line:** `yield item[0]`

### Q80 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 135
```python
            yield item[0]

    def to_header(self):
        """Convert the header set into an HTTP header string."""
        result = []
        for value, quality in self:
            if quality != 1:
                value = f"{value};q={quality}"
```
**Answer line:** `result.append(value)`

### Q81 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 145
```python

    def __str__(self):
        return self.to_header()

    def _best_single_match(self, match):
        for client_item, quality in self:
            if self._value_matches(match, client_item):
                # self is sorted by specificity descending, we can exit
```
**Answer line:** `return client_item, quality`

### Q82 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 154
```python
        return None

    def best_match(self, matches, default=None):
        """Returns the best match from a list of possible matches based
        on the specificity and quality of the client. If two items have the
        same quality and specificity, the one is returned that comes first.

        :param matches: a list of matches to check for
```
**Answer line:** `:param default: the value that is returned if none match`

### Q83 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 162
```python
        :param default: the value that is returned if none match
        """
        result = default
        best_quality = -1
        best_specificity = (-1,)
        for server_item in matches:
            match = self._best_single_match(server_item)
            if not match:
```
**Answer line:** `continue`

### Q84 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 170
```python
                continue
            client_item, quality = match
            specificity = self._specificity(client_item)
            if quality <= 0 or quality < best_quality:
                continue
            # better quality or same quality but more specific => better match
            if quality > best_quality or specificity > best_specificity:
                result = server_item
```
**Answer line:** `best_quality = quality`

### Q85 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 178
```python
                best_quality = quality
                best_specificity = specificity
        return result

    @property
    def best(self):
        """The best match as value."""
        if self:
```
**Answer line:** `return self[0][0]`

### Q86 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 193
```python
    return _mime_split_re.split(value.lower())


class MIMEAccept(Accept):
    """Like :class:`Accept` but with special methods and behavior for
    mimetypes.
    """

```
**Answer line:** `def _specificity(self, value):`

### Q87 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 207
```python
            return False

        # value comes from the application, tell the developer when it
        # doesn't look valid.
        if "/" not in value:
            raise ValueError(f"invalid mimetype {value!r}")

        # Split the match value into type, subtype, and a sorted list of parameters.
```
**Answer line:** `normalized_value = _normalize_mime(value)`

### Q88 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 218
```python

        # "*/*" is the only valid value that can start with "*".
        if value_type == "*" and value_subtype != "*":
            raise ValueError(f"invalid mimetype {value!r}")

        # Split the accept item into type, subtype, and parameters.
        normalized_item = _normalize_mime(item)
        item_type, item_subtype = normalized_item[:2]
```
**Answer line:** `item_params = sorted(normalized_item[2:])`

### Q89 · web/client-werkzeug · `src/werkzeug/datastructures/accept.py` line 228
```python
        # "*/not-*" from the client is invalid, can't match.
        if item_type == "*" and item_subtype != "*":
            return False

        return (
            (item_type == "*" and item_subtype == "*")
            or (value_type == "*" and value_subtype == "*")
        ) or (
```
**Answer line:** `item_type == value_type`

### Q90 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 4
```python
"""Object representations for debugging purposes. Unlike the default
repr, these expose more information and produce HTML instead of ASCII.

```
**Answer line:** `Together with the CSS and JavaScript of the debugger this gives a`

### Q91 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 14
```python
"""

from __future__ import annotations

import codecs
import re
import sys
import typing as t
```
**Answer line:** `from collections import deque`

### Q92 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 24
```python

from markupsafe import escape

missing = object()
_paragraph_re = re.compile(r"(?:\r\n|\r|\n){2,}")
RegexType = type(_paragraph_re)

HELP_HTML = """\
```
**Answer line:** `<div class=box>`

### Q93 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 32
```python
<div class=box>
  <h3>%(title)s</h3>
  <pre class=help>%(text)s</pre>
</div>\
"""
OBJECT_DUMP_HTML = """\
<div class=box>
  <h3>%(title)s</h3>
```
**Answer line:** `%(repr)s`

### Q94 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 44
```python


def debug_repr(obj: object) -> str:
    """Creates a debug repr of an object as HTML string."""
    return DebugReprGenerator().repr(obj)


def dump(obj: object = missing) -> None:
```
**Answer line:** `"""Print the object details to stdout._write (for the interactive`

### Q95 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 52
```python
    """Print the object details to stdout._write (for the interactive
    console of the web debugger.
    """
    gen = DebugReprGenerator()
    if obj is missing:
        rv = gen.dump_locals(sys._getframe(1).f_locals)
    else:
        rv = gen.dump_object(obj)
```
**Answer line:** `sys.stdout._write(rv)  # type: ignore`

### Q96 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 64
```python
    """Displays an HTML version of the normal help, for the interactive
    debugger only because it requires a patched sys.stdout.
    """

    def __repr__(self) -> str:
        return "Type help(object) for help about object."

    def __call__(self, topic: t.Any | None = None) -> None:
```
**Answer line:** `if topic is None:`

### Q97 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 72
```python
        if topic is None:
            sys.stdout._write(f"<span class=help>{self!r}</span>")  # type: ignore
            return
        import pydoc

        pydoc.help(topic)
        rv = sys.stdout.reset()  # type: ignore
        paragraphs = _paragraph_re.split(rv)
```
**Answer line:** `if len(paragraphs) > 1:`

### Q98 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 81
```python
            title = paragraphs[0]
            text = "\n\n".join(paragraphs[1:])
        else:
            title = "Help"
            text = paragraphs[0]
        sys.stdout._write(HELP_HTML % {"title": title, "text": text})  # type: ignore


```
**Answer line:** `helper = _Helper()`

### Q99 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 90
```python


def _add_subclass_info(inner: str, obj: object, base: type | tuple[type, ...]) -> str:
    if isinstance(base, tuple):
        for cls in base:
            if type(obj) is cls:
                return inner
    elif type(obj) is base:
```
**Answer line:** `return inner`

### Q100 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 99
```python
    module = ""
    if obj.__class__.__module__ not in ("__builtin__", "exceptions"):
        module = f'<span class="module">{obj.__class__.__module__}.</span>'
    return f"{module}{type(obj).__name__}({inner})"


def _sequence_repr_maker(
    left: str, right: str, base: type, limit: int = 8
```
**Answer line:** `) -> t.Callable[[DebugReprGenerator, t.Iterable[t.Any], bool], str]:`

### Q101 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 106
```python
    left: str, right: str, base: type, limit: int = 8
) -> t.Callable[[DebugReprGenerator, t.Iterable[t.Any], bool], str]:
    def proxy(self: DebugReprGenerator, obj: t.Iterable[t.Any], recursive: bool) -> str:
        if recursive:
            return _add_subclass_info(f"{left}...{right}", obj, base)
        buf = [left]
        have_extended_section = False
        for idx, item in enumerate(obj):
```
**Answer line:** `if idx:`

### Q102 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 113
```python
        for idx, item in enumerate(obj):
            if idx:
                buf.append(", ")
            if idx == limit:
                buf.append('<span class="extended">')
                have_extended_section = True
            buf.append(self.repr(item))
        if have_extended_section:
```
**Answer line:** `buf.append("</span>")`

### Q103 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 124
```python

    return proxy


class DebugReprGenerator:
    def __init__(self) -> None:
        self._stack: list[t.Any] = []

```
**Answer line:** `list_repr = _sequence_repr_maker("[", "]", list)`

### Q104 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 133
```python
    tuple_repr = _sequence_repr_maker("(", ")", tuple)
    set_repr = _sequence_repr_maker("set([", "])", set)
    frozenset_repr = _sequence_repr_maker("frozenset([", "])", frozenset)
    deque_repr = _sequence_repr_maker(
        '<span class="module">collections.</span>deque([', "])", deque
    )

    def regex_repr(self, obj: t.Pattern[t.AnyStr]) -> str:
```
**Answer line:** `pattern = repr(obj.pattern)`

### Q105 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 143
```python
        pattern = f"r{pattern}"
        return f're.compile(<span class="string regex">{pattern}</span>)'

    def string_repr(self, obj: str | bytes, limit: int = 70) -> str:
        buf = ['<span class="string">']
        r = repr(obj)

        # shorten the repr when the hidden part would be at least 3 chars
```
**Answer line:** `if len(r) - limit > 2:`

### Q106 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 153
```python
                (
                    escape(r[:limit]),
                    '<span class="extended">',
                    escape(r[limit:]),
                    "</span>",
                )
            )
        else:
```
**Answer line:** `buf.append(escape(r))`

### Q107 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 166
```python
        # if the repr looks like a standard string, add subclass info if needed
        if r[0] in "'\"" or (r[0] == "b" and r[1] in "'\""):
            return _add_subclass_info(out, obj, (bytes, str))

        # otherwise, assume the repr distinguishes the subclass already
        return out

    def dict_repr(
```
**Answer line:** `self,`

### Q108 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 173
```python
    def dict_repr(
        self,
        d: dict[int, None] | dict[str, int] | dict[str | int, int],
        recursive: bool,
        limit: int = 5,
    ) -> str:
        if recursive:
            return _add_subclass_info("{...}", d, dict)
```
**Answer line:** `buf = ["{"]`

### Q109 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 180
```python
            return _add_subclass_info("{...}", d, dict)
        buf = ["{"]
        have_extended_section = False
        for idx, (key, value) in enumerate(d.items()):
            if idx:
                buf.append(", ")
            if idx == limit - 1:
                buf.append('<span class="extended">')
```
**Answer line:** `have_extended_section = True`

### Q110 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 188
```python
                have_extended_section = True
            buf.append(
                f'<span class="pair"><span class="key">{self.repr(key)}</span>:'
                f' <span class="value">{self.repr(value)}</span></span>'
            )
        if have_extended_section:
            buf.append("</span>")
        buf.append("}")
```
**Answer line:** `return _add_subclass_info("".join(buf), d, dict)`

### Q111 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 197
```python

    def object_repr(self, obj: t.Any) -> str:
        r = repr(obj)
        return f'<span class="object">{escape(r)}</span>'

    def dispatch_repr(self, obj: t.Any, recursive: bool) -> str:
        if obj is helper:
            return f'<span class="help">{helper!r}</span>'
```
**Answer line:** `if isinstance(obj, (int, float, complex)):`

### Q112 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 204
```python
            return f'<span class="help">{helper!r}</span>'
        if isinstance(obj, (int, float, complex)):
            return f'<span class="number">{obj!r}</span>'
        if isinstance(obj, str) or isinstance(obj, bytes):
            return self.string_repr(obj)
        if isinstance(obj, RegexType):
            return self.regex_repr(obj)
        if isinstance(obj, list):
```
**Answer line:** `return self.list_repr(obj, recursive)`

### Q113 · web/client-werkzeug · `src/werkzeug/debug/repr.py` line 211
```python
        if isinstance(obj, list):
            return self.list_repr(obj, recursive)
        if isinstance(obj, tuple):
            return self.tuple_repr(obj, recursive)
        if isinstance(obj, set):
            return self.set_repr(obj, recursive)
        if isinstance(obj, frozenset):
            return self.frozenset_repr(obj, recursive)
```
**Answer line:** `if isinstance(obj, dict):`

### Q114 · web/client-werkzeug · `src/werkzeug/test.py` line 4
```python
from __future__ import annotations

import dataclasses
```
**Answer line:** `import mimetypes`

### Q115 · web/client-werkzeug · `src/werkzeug/test.py` line 11
```python
import dataclasses
import mimetypes
import sys
import typing as t
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from itertools import chain
```
**Answer line:** `from random import random`

### Q116 · web/client-werkzeug · `src/werkzeug/test.py` line 19
```python
from random import random
from tempfile import TemporaryFile
from time import time
from urllib.parse import unquote
from urllib.parse import urlsplit
from urllib.parse import urlunsplit

from ._internal import _get_environ
```
**Answer line:** `from ._internal import _wsgi_decoding_dance`

### Q117 · web/client-werkzeug · `src/werkzeug/test.py` line 26
```python
from ._internal import _get_environ
from ._internal import _wsgi_decoding_dance
from ._internal import _wsgi_encoding_dance
from .datastructures import Authorization
from .datastructures import CallbackDict
from .datastructures import CombinedMultiDict
from .datastructures import EnvironHeaders
from .datastructures import FileMultiDict
```
**Answer line:** `from .datastructures import Headers`

### Q118 · web/client-werkzeug · `src/werkzeug/test.py` line 33
```python
from .datastructures import FileMultiDict
from .datastructures import Headers
from .datastructures import MultiDict
from .http import dump_cookie
from .http import dump_options_header
from .http import parse_cookie
from .http import parse_date
from .http import parse_options_header
```
**Answer line:** `from .sansio.multipart import Data`

### Q119 · web/client-werkzeug · `src/werkzeug/test.py` line 40
```python
from .http import parse_options_header
from .sansio.multipart import Data
from .sansio.multipart import Epilogue
from .sansio.multipart import Field
from .sansio.multipart import File
from .sansio.multipart import MultipartEncoder
from .sansio.multipart import Preamble
from .urls import _urlencode
```
**Answer line:** `from .urls import iri_to_uri`

### Q120 · web/client-werkzeug · `src/werkzeug/test.py` line 48
```python
from .urls import iri_to_uri
from .utils import cached_property
from .utils import get_content_type
from .wrappers.request import Request
from .wrappers.response import Response
from .wsgi import ClosingIterator
from .wsgi import get_current_url

```
**Answer line:** `if t.TYPE_CHECKING:`

### Q121 · web/client-werkzeug · `src/werkzeug/test.py` line 57
```python
    import typing_extensions as te
    from _typeshed.wsgi import WSGIApplication
    from _typeshed.wsgi import WSGIEnvironment


def stream_encode_multipart(
    data: t.Mapping[str, t.Any],
    use_tempfile: bool = True,
```
**Answer line:** `threshold: int = 1024 * 500,`

### Q122 · web/client-werkzeug · `src/werkzeug/test.py` line 65
```python
    threshold: int = 1024 * 500,
    boundary: str | None = None,
) -> tuple[t.IO[bytes], int, str]:
    """Encode a dict of values (either strings or file descriptors or
    :class:`FileStorage` objects.) into a multipart encoded string stored
    in a file descriptor.

    .. versionchanged:: 3.0
```
**Answer line:** `The ``charset`` parameter was removed.`

### Q123 · web/client-werkzeug · `src/werkzeug/test.py` line 75
```python
    if boundary is None:
        boundary = f"---------------WerkzeugFormPart_{time()}{random()}"

    stream: t.IO[bytes] = BytesIO()
    total_length = 0
    on_disk = False
    write_binary: t.Callable[[bytes], int]

```
**Answer line:** `if use_tempfile:`

### Q124 · web/client-werkzeug · `src/werkzeug/test.py` line 85
```python
        def write_binary(s: bytes) -> int:
            nonlocal stream, total_length, on_disk

            if on_disk:
                return stream.write(s)
            else:
                length = len(s)

```
**Answer line:** `if length + total_length <= threshold:`

### Q125 · web/client-werkzeug · `src/werkzeug/test.py` line 92
```python

                if length + total_length <= threshold:
                    stream.write(s)
                else:
                    new_stream = t.cast(t.IO[bytes], TemporaryFile("wb+"))
                    new_stream.write(stream.getvalue())  # type: ignore
                    new_stream.write(s)
                    stream = new_stream
```
**Answer line:** `on_disk = True`

### Q126 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 4
```python
"""
Get API information encoded in C files.

```
**Answer line:** `See ``find_function`` for how functions should be formatted, and`

### Q127 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 13
```python
``read_order`` for how the order of the functions should be
specified.

"""
import hashlib
import io
import os
import re
```
**Answer line:** `import sys`

### Q128 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 25
```python
from os.path import join


def get_processor():
    # Convoluted because we can't import from numpy.distutils
    # (numpy is not yet built)
    conv_template_path = os.path.join(
        os.path.dirname(__file__),
```
**Answer line:** `'..', '..', 'distutils', 'conv_template.py'`

### Q129 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 38
```python
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.process_file


process_c_file = get_processor()


```
**Answer line:** `__docformat__ = 'restructuredtext'`

### Q130 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 47
```python

# The files under src/ that are scanned for API functions
API_FILES = [join('multiarray', 'alloc.c'),
             join('multiarray', 'abstractdtypes.c'),
             join('multiarray', 'arrayfunction_override.c'),
             join('multiarray', 'array_api_standard.c'),
             join('multiarray', 'array_assign_array.c'),
             join('multiarray', 'array_assign_scalar.c'),
```
**Answer line:** `join('multiarray', 'array_coercion.c'),`

### Q131 · scientific/client-numpy · `numpy/_core/code_generators/genapi.py` line 54
```python
             join('multiarray', 'array_assign_scalar.c'),
             join('multiarray', 'array_coercion.c'),
             join('multiarray', 'array_converter.c'),
             join('multiarray', 'array_method.c'),
             join('multiarray', 'arrayobject.c'),
             join('multiarray', 'arraytypes.c.src'),
             join('multiarray', 'buffer.c'),
             join('multiarray', 'calculation.c'),
```
**Answer line:** `join('multiarray', 'common_dtype.c'),`

### Q132 · scientific/client-numpy · `numpy/_core/defchararray.py` line 5
```python
"""
This module contains a set of functions for vectorized string
operations and methods.

```
**Answer line:** `.. note::`

### Q133 · scientific/client-numpy · `numpy/_core/defchararray.py` line 13
```python
.. note::
   The `chararray` class exists for backwards compatibility with
   Numarray, it is not recommended for new development. Starting from numpy
   1.4, if one needs arrays of strings, it is recommended to use arrays of
   `dtype` `object_`, `bytes_` or `str_`, and use the free functions
   in the `numpy.char` module for fast vectorized string operations.

Some methods will only be available if the corresponding string method is
```
**Answer line:** `available in your version of Python.`

### Q134 · scientific/client-numpy · `numpy/_core/defchararray.py` line 24
```python

"""
import functools

import numpy as np
from .._utils import set_module
from .numerictypes import bytes_, str_, character
from .numeric import ndarray, array as narray, asarray as asnarray
```
**Answer line:** `from numpy._core.multiarray import compare_chararrays`

### Q135 · scientific/client-numpy · `numpy/_core/defchararray.py` line 32
```python
from numpy._core.multiarray import compare_chararrays
from numpy._core import overrides
from numpy.strings import *
from numpy.strings import (
    multiply as strings_multiply,
    partition as strings_partition,
    rpartition as strings_rpartition,
)
```
**Answer line:** `from numpy._core.strings import (`

### Q136 · scientific/client-numpy · `numpy/_core/defchararray.py` line 41
```python
    _split as split,
    _rsplit as rsplit,
    _splitlines as splitlines,
    _join as join,
)

__all__ = [
    'equal', 'not_equal', 'greater_equal', 'less_equal',
```
**Answer line:** `'greater', 'less', 'str_len', 'add', 'multiply', 'mod', 'capitalize',`

### Q137 · scientific/client-numpy · `numpy/_core/defchararray.py` line 48
```python
    'equal', 'not_equal', 'greater_equal', 'less_equal',
    'greater', 'less', 'str_len', 'add', 'multiply', 'mod', 'capitalize',
    'center', 'count', 'decode', 'encode', 'endswith', 'expandtabs',
    'find', 'index', 'isalnum', 'isalpha', 'isdigit', 'islower', 'isspace',
    'istitle', 'isupper', 'join', 'ljust', 'lower', 'lstrip', 'partition',
    'replace', 'rfind', 'rindex', 'rjust', 'rpartition', 'rsplit',
    'rstrip', 'split', 'splitlines', 'startswith', 'strip', 'swapcase',
    'title', 'translate', 'upper', 'zfill', 'isnumeric', 'isdecimal',
```
**Answer line:** `'array', 'asarray', 'compare_chararrays', 'chararray'`

### Q138 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 5
```python
"""A module containing the `_NestedSequence` protocol."""

from __future__ import annotations

```
**Answer line:** `from collections.abc import Iterator`

### Q139 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 15
```python
    Any,
    TypeVar,
    Protocol,
    runtime_checkable,
)

__all__ = ["_NestedSequence"]

```
**Answer line:** `_T_co = TypeVar("_T_co", covariant=True)`

### Q140 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 25
```python

@runtime_checkable
class _NestedSequence(Protocol[_T_co]):
    """A protocol for representing nested sequences.

    Warning
    -------
    `_NestedSequence` currently does not work in combination with typevars,
```
**Answer line:** `*e.g.* ``def func(a: _NestedSequnce[T]) -> T: ...``.`

### Q141 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 34
```python

    See Also
    --------
    collections.abc.Sequence
        ABCs for read-only and mutable :term:`sequences`.

    Examples
    --------
```
**Answer line:** `.. code-block:: python`

### Q142 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 45
```python

        >>> from typing import TYPE_CHECKING
        >>> import numpy as np
        >>> from numpy._typing import _NestedSequence

        >>> def get_dtype(seq: _NestedSequence[float]) -> np.dtype[np.float64]:
        ...     return np.asarray(seq).dtype

```
**Answer line:** `>>> a = get_dtype([1.0])`

### Q143 · scientific/client-numpy · `numpy/_typing/_nested_sequence.py` line 53
```python
        >>> a = get_dtype([1.0])
        >>> b = get_dtype([[1.0]])
        >>> c = get_dtype([[[1.0]]])
        >>> d = get_dtype([[[[1.0]]]])

        >>> if TYPE_CHECKING:
        ...     reveal_locals()
        ...     # note: Revealed local types are:
```
**Answer line:** `...     # note:     a: numpy.dtype[numpy.floating[numpy._typing._64Bit]]`

### Q144 · scientific/client-numpy · `numpy/core/_utils.py` line 4
```python
import warnings


```
**Answer line:** `def _raise_warning(attr: str, submodule: str = None) -> None:`

### Q145 · scientific/client-numpy · `numpy/core/_utils.py` line 11
```python

def _raise_warning(attr: str, submodule: str = None) -> None:
    new_module = "numpy._core"
    old_module = "numpy.core"
    if submodule is not None:
        new_module = f"{new_module}.{submodule}"
        old_module = f"{old_module}.{submodule}"
    warnings.warn(
```
**Answer line:** `f"{old_module} is deprecated and has been renamed to {new_module}. "`

### Q146 · scientific/client-numpy · `numpy/core/_utils.py` line 18
```python
    warnings.warn(
        f"{old_module} is deprecated and has been renamed to {new_module}. "
        "The numpy._core namespace contains private NumPy internals and its "
        "use is discouraged, as NumPy internals can change without warning in "
        "any release. In practice, most real-world usage of numpy.core is to "
        "access functionality in the public NumPy API. If that is the case, "
        "use the public NumPy API. If not, you are using NumPy internals. "
        "If you would still like to access an internal attribute, "
```
**Answer line:** `f"use {new_module}.{attr}.",`

### Q147 · scientific/client-numpy · `numpy/distutils/armccompiler.py` line 6
```python
from distutils.unixccompiler import UnixCCompiler                              

class ArmCCompiler(UnixCCompiler):

    """
```
**Answer line:** `Arm compiler.`

### Q148 · scientific/client-numpy · `numpy/distutils/armccompiler.py` line 16
```python

    compiler_type = 'arm'
    cc_exe = 'armclang'
    cxx_exe = 'armclang++'

    def __init__(self, verbose=0, dry_run=0, force=0):
        UnixCCompiler.__init__(self, verbose, dry_run, force)
        cc_compiler = self.cc_exe
```
**Answer line:** `cxx_compiler = self.cxx_exe`

### Q149 · scientific/client-numpy · `numpy/distutils/armccompiler.py` line 23
```python
        cc_compiler = self.cc_exe
        cxx_compiler = self.cxx_exe
        self.set_executables(compiler=cc_compiler +
                                      ' -O3 -fPIC',
                             compiler_so=cc_compiler +
                                         ' -O3 -fPIC',
                             compiler_cxx=cxx_compiler +
                                          ' -O3 -fPIC',
```
**Answer line:** `linker_exe=cc_compiler +`

### Q150 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 4
```python
"""This module implements additional tests ala autoconf which can be useful.

"""
```
**Answer line:** `import textwrap`

### Q151 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 17
```python
    """Return the inline identifier (may be empty)."""
    cmd._check_compiler()
    body = textwrap.dedent("""
        #ifndef __cplusplus
        static %(inline)s int static_func (void)
        {
            return 0;
        }
```
**Answer line:** `%(inline)s int nostatic_func (void)`

### Q152 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 31
```python
    for kw in ['inline', '__inline__', '__inline']:
        st = cmd.try_compile(body % {'inline': kw}, None, None)
        if st:
            return kw

    return ''


```
**Answer line:** `def check_restrict(cmd):`

### Q153 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 41
```python
    cmd._check_compiler()
    body = textwrap.dedent("""
        static int static_func (char * %(restrict)s a)
        {
            return 0;
        }
        """)

```
**Answer line:** `for kw in ['restrict', '__restrict__', '__restrict']:`

### Q154 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 52
```python
            return kw

    return ''


def check_compiler_gcc(cmd):
    """Check if the compiler is GCC."""

```
**Answer line:** `cmd._check_compiler()`

### Q155 · scientific/client-numpy · `numpy/distutils/command/autodist.py` line 68
```python
            return 0;
        }
        """)
    return cmd.try_compile(body, None, None)


def check_gcc_version_at_least(cmd, major, minor=0, patchlevel=0):
    """
```
**Answer line:** `Check that the gcc version is at least the specified version."""`

### Q156 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 4
```python
""" Modified version of build_clib that handles fortran source files.
"""
import os
```
**Answer line:** `from glob import glob`

### Q157 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 12
```python
from glob import glob
import shutil
from distutils.command.build_clib import build_clib as old_build_clib
from distutils.errors import DistutilsSetupError, DistutilsError, \
    DistutilsFileError

from numpy.distutils import log
from distutils.dep_util import newer_group
```
**Answer line:** `from numpy.distutils.misc_util import (`

### Q158 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 22
```python
    has_cxx_sources, has_f_sources, is_sequence
)
from numpy.distutils.ccompiler_opt import new_ccompiler_opt

# Fix Python distutils bug sf #1718574:
_l = old_build_clib.user_options
for _i in range(len(_l)):
    if _l[_i][0] in ['build-clib', 'build-temp']:
```
**Answer line:** `_l[_i] = (_l[_i][0] + '=',) + _l[_i][1:]`

### Q159 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 34
```python
class build_clib(old_build_clib):

    description = "build C/C++/F libraries used by Python extensions"

    user_options = old_build_clib.user_options + [
        ('fcompiler=', None,
         "specify the Fortran compiler type"),
        ('inplace', 'i', 'Build in-place'),
```
**Answer line:** `('parallel=', 'j',`

### Q160 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 41
```python
        ('inplace', 'i', 'Build in-place'),
        ('parallel=', 'j',
         "number of parallel jobs"),
        ('warn-error', None,
         "turn all warnings into errors (-Werror)"),
        ('cpu-baseline=', None,
         "specify a list of enabled baseline CPU optimizations"),
        ('cpu-dispatch=', None,
```
**Answer line:** `"specify a list of dispatched CPU optimizations"),`

### Q161 · scientific/client-numpy · `numpy/distutils/command/build_clib.py` line 51
```python
         "disable CPU optimized code(dispatch,simd,fast...)"),
    ]

    boolean_options = old_build_clib.boolean_options + \
    ['inplace', 'warn-error', 'disable-optimization']

    def initialize_options(self):
        old_build_clib.initialize_options(self)
```
**Answer line:** `self.fcompiler = None`

### Q162 · scientific/client-numpy · `numpy/distutils/command/sdist.py` line 4
```python
import sys
if 'setuptools' in sys.modules:
    from setuptools.command.sdist import sdist as old_sdist
```
**Answer line:** `else:`

### Q163 · scientific/client-numpy · `numpy/distutils/command/sdist.py` line 16
```python

class sdist(old_sdist):

    def add_defaults (self):
        old_sdist.add_defaults(self)

        dist = self.distribution

```
**Answer line:** `if dist.has_data_files():`

### Q164 · scientific/client-numpy · `numpy/distutils/command/sdist.py` line 24
```python
        if dist.has_data_files():
            for data in dist.data_files:
                self.filelist.extend(get_data_files(data))

        if dist.has_headers():
            headers = []
            for h in dist.headers:
                if isinstance(h, str): headers.append(h)
```
**Answer line:** `else: headers.append(h[1])`

### Q165 · scientific/client-numpy · `numpy/distutils/fcompiler/fujitsu.py` line 4
```python
"""
fujitsu

```
**Answer line:** `Supports Fujitsu compiler function.`

### Q166 · scientific/client-numpy · `numpy/distutils/fcompiler/fujitsu.py` line 15
```python
from numpy.distutils.fcompiler import FCompiler

compilers = ['FujitsuFCompiler']

class FujitsuFCompiler(FCompiler):
    compiler_type = 'fujitsu'
    description = 'Fujitsu Fortran Compiler'

```
**Answer line:** `possible_executables = ['frt']`

### Q167 · scientific/client-numpy · `numpy/distutils/fcompiler/fujitsu.py` line 25
```python
    # $ frt --version
    # frt (FRT) x.x.x yyyymmdd

    executables = {
        'version_cmd'  : ["<F77>", "--version"],
        'compiler_f77' : ["frt", "-Fixed"],
        'compiler_fix' : ["frt", "-Fixed"],
        'compiler_f90' : ["frt"],
```
**Answer line:** `'linker_so'    : ["frt", "-shared"],`

### Q168 · scientific/client-numpy · `numpy/distutils/fcompiler/fujitsu.py` line 34
```python
        'archiver'     : ["ar", "-cr"],
        'ranlib'       : ["ranlib"]
        }
    pic_flags = ['-KPIC']
    module_dir_switch = '-M'
    module_include_switch = '-I'

    def get_flags_opt(self):
```
**Answer line:** `return ['-O3']`

### Q169 · scientific/client-numpy · `numpy/distutils/fcompiler/fujitsu.py` line 42
```python
        return ['-O3']
    def get_flags_debug(self):
        return ['-g']
    def runtime_library_dir_option(self, dir):
        return f'-Wl,-rpath={dir}'
    def get_libraries(self):
        return ['fj90f', 'fj90i', 'fjsrcinfo']

```
**Answer line:** `if __name__ == '__main__':`

### Q170 · scientific/client-numpy · `numpy/distutils/fcompiler/g95.py` line 4
```python
# http://g95.sourceforge.net/
from numpy.distutils.fcompiler import FCompiler

```
**Answer line:** `compilers = ['G95FCompiler']`

### Q171 · scientific/client-numpy · `numpy/distutils/fcompiler/g95.py` line 20
```python
    # G95 (GCC 4.0.3 (g95!) May 22 2006)

    version_pattern = r'G95 \((GCC (?P<gccversion>[\d.]+)|.*?) \(g95 (?P<version>.*)!\) (?P<date>.*)\).*'
    # $ g95 --version
    # G95 (GCC 4.0.3 (g95 0.90!) Aug 22 2006)

    executables = {
        'version_cmd'  : ["<F90>", "--version"],
```
**Answer line:** `'compiler_f77' : ["g95", "-ffixed-form"],`

### Q172 · scientific/client-numpy · `numpy/distutils/fcompiler/g95.py` line 28
```python
        'compiler_f77' : ["g95", "-ffixed-form"],
        'compiler_fix' : ["g95", "-ffixed-form"],
        'compiler_f90' : ["g95"],
        'linker_so'    : ["<F90>", "-shared"],
        'archiver'     : ["ar", "-cr"],
        'ranlib'       : ["ranlib"]
        }
    pic_flags = ['-fpic']
```
**Answer line:** `module_dir_switch = '-fmod='`

### Q173 · scientific/client-numpy · `numpy/distutils/fcompiler/g95.py` line 36
```python
    module_dir_switch = '-fmod='
    module_include_switch = '-I'

    def get_flags(self):
        return ['-fno-second-underscore']
    def get_flags_opt(self):
        return ['-O']
    def get_flags_debug(self):
```
**Answer line:** `return ['-g']`

### Q174 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 5
```python
from numpy.distutils.fcompiler import FCompiler

compilers = ['NVHPCFCompiler']

```
**Answer line:** `class NVHPCFCompiler(FCompiler):`

### Q175 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 16
```python
    https://developer.nvidia.com/hpc-sdk
   
    Since august 2020 the NVIDIA HPC SDK includes the compilers formerly known as The Portland Group compilers,
    https://www.pgroup.com/index.htm.
    See also `numpy.distutils.fcompiler.pg`.
    """

    compiler_type = 'nv'
```
**Answer line:** `description = 'NVIDIA HPC SDK'`

### Q176 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 24
```python
    description = 'NVIDIA HPC SDK'
    version_pattern = r'\s*(nvfortran|.+ \(aka nvfortran\)) (?P<version>[\d.-]+).*'

    executables = {
        'version_cmd': ["<F90>", "-V"],
        'compiler_f77': ["nvfortran"],
        'compiler_fix': ["nvfortran", "-Mfixed"],
        'compiler_f90': ["nvfortran"],
```
**Answer line:** `'linker_so': ["<F90>"],`

### Q177 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 34
```python
        'ranlib': ["ranlib"]
    }
    pic_flags = ['-fpic']

    module_dir_switch = '-module '
    module_include_switch = '-I'

    def get_flags(self):
```
**Answer line:** `opt = ['-Minform=inform', '-Mnosecond_underscore']`

### Q178 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 44
```python

    def get_flags_opt(self):
        return ['-fast']

    def get_flags_debug(self):
        return ['-g']

    def get_flags_linker_so(self):
```
**Answer line:** `return ["-shared", '-fpic']`

### Q179 · scientific/client-numpy · `numpy/distutils/fcompiler/nv.py` line 53
```python

    def runtime_library_dir_option(self, dir):
        return '-R%s' % dir

if __name__ == '__main__':
    from distutils import log
    log.set_verbosity(2)
    from numpy.distutils import customized_fcompiler
```
**Answer line:** `print(customized_fcompiler(compiler='nv').get_version())`

### Q180 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 4
```python
import os
from distutils.msvc9compiler import MSVCCompiler as _MSVCCompiler

```
**Answer line:** `from .system_info import platform_bits`

### Q181 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 14
```python

def _merge(old, new):
    """Concatenate two environment paths avoiding repeats.

    Here `old` is the environment string before the base class initialize
    function is called and `new` is the string after the call. The new string
    will be a fixed string if it is not obtained from the current environment,
    or the same as the old string if obtained from the same environment. The aim
```
**Answer line:** `here is not to append the new string if it is already contained in the old`

### Q182 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 22
```python
    here is not to append the new string if it is already contained in the old
    string so as to limit the growth of the environment string.

    Parameters
    ----------
    old : string
        Previous environment string.
    new : string
```
**Answer line:** `New environment string.`

### Q183 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 32
```python
    Returns
    -------
    ret : string
        Updated environment string.

    """
    if not old:
        return new
```
**Answer line:** `if new in old:`

### Q184 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 46
```python

class MSVCCompiler(_MSVCCompiler):
    def __init__(self, verbose=0, dry_run=0, force=0):
        _MSVCCompiler.__init__(self, verbose, dry_run, force)

    def initialize(self, plat_name=None):
        # The 'lib' and 'include' variables may be overwritten
        # by MSVCCompiler.initialize, so save them for later merge.
```
**Answer line:** `environ_lib = os.getenv('lib')`

### Q185 · scientific/client-numpy · `numpy/distutils/msvc9compiler.py` line 58
```python
        # Merge current and previous values of 'lib' and 'include'
        os.environ['lib'] = _merge(environ_lib, os.environ['lib'])
        os.environ['include'] = _merge(environ_include, os.environ['include'])

        # msvc9 building for 32 bits requires SSE2 to work around a
        # compiler bug.
        if platform_bits == 32:
            self.compile_options += ['/arch:SSE2']
```
**Answer line:** `self.compile_options_debug += ['/arch:SSE2']`

### Q186 · scientific/client-pandas · `pandas/_testing/asserters.py` line 4
```python
from __future__ import annotations

import operator
```
**Answer line:** `from typing import (`

### Q187 · scientific/client-pandas · `pandas/_testing/asserters.py` line 14
```python
    Literal,
    NoReturn,
    cast,
)

import numpy as np

from pandas._libs import lib
```
**Answer line:** `from pandas._libs.missing import is_matching_na`

### Q188 · scientific/client-pandas · `pandas/_testing/asserters.py` line 22
```python
from pandas._libs.missing import is_matching_na
from pandas._libs.sparse import SparseIndex
import pandas._libs.testing as _testing
from pandas._libs.tslibs.np_datetime import compare_mismatched_resolutions

from pandas.core.dtypes.common import (
    is_bool,
    is_float_dtype,
```
**Answer line:** `is_integer_dtype,`

### Q189 · scientific/client-pandas · `pandas/_testing/asserters.py` line 30
```python
    is_integer_dtype,
    is_number,
    is_numeric_dtype,
    needs_i8_conversion,
)
from pandas.core.dtypes.dtypes import (
    CategoricalDtype,
    DatetimeTZDtype,
```
**Answer line:** `ExtensionDtype,`

### Q190 · scientific/client-pandas · `pandas/_testing/asserters.py` line 39
```python
    NumpyEADtype,
)
from pandas.core.dtypes.missing import array_equivalent

import pandas as pd
from pandas import (
    Categorical,
    DataFrame,
```
**Answer line:** `DatetimeIndex,`

### Q191 · scientific/client-pandas · `pandas/_testing/asserters.py` line 46
```python
    DataFrame,
    DatetimeIndex,
    Index,
    IntervalDtype,
    IntervalIndex,
    MultiIndex,
    PeriodIndex,
    RangeIndex,
```
**Answer line:** `Series,`

### Q192 · scientific/client-pandas · `pandas/compat/__init__.py` line 5
```python
"""
compat
======

```
**Answer line:** `Cross-compatible functions for different versions of Python.`

### Q193 · scientific/client-pandas · `pandas/compat/__init__.py` line 15
```python
Other items:
* platform checker
"""
from __future__ import annotations

import os
import platform
import sys
```
**Answer line:** `from typing import TYPE_CHECKING`

### Q194 · scientific/client-pandas · `pandas/compat/__init__.py` line 23
```python
from typing import TYPE_CHECKING

from pandas.compat._constants import (
    IS64,
    ISMUSL,
    PY310,
    PY311,
    PY312,
```
**Answer line:** `PYPY,`

### Q195 · scientific/client-pandas · `pandas/compat/__init__.py` line 31
```python
    PYPY,
)
import pandas.compat.compressors
from pandas.compat.numpy import is_numpy_dev
from pandas.compat.pyarrow import (
    pa_version_under10p1,
    pa_version_under11p0,
    pa_version_under13p0,
```
**Answer line:** `pa_version_under14p0,`

### Q196 · scientific/client-pandas · `pandas/compat/__init__.py` line 43
```python
)

if TYPE_CHECKING:
    from pandas._typing import F


def set_function_name(f: F, name: str, cls: type) -> F:
    """
```
**Answer line:** `Bind the name/qualname attributes of the function.`

### Q197 · scientific/client-pandas · `pandas/compat/__init__.py` line 55
```python
    f.__module__ = cls.__module__
    return f


def is_platform_little_endian() -> bool:
    """
    Checking if the running platform is little endian.

```
**Answer line:** `Returns`

### Q198 · scientific/client-pandas · `pandas/compat/_constants.py` line 5
```python
"""
_constants
======

```
**Answer line:** `Constants relevant for the Python implementation.`

### Q199 · scientific/client-pandas · `pandas/compat/_constants.py` line 17
```python

import platform
import sys
import sysconfig

IS64 = sys.maxsize > 2**32

PY310 = sys.version_info >= (3, 10)
```
**Answer line:** `PY311 = sys.version_info >= (3, 11)`

### Q200 · scientific/client-pandas · `pandas/compat/_constants.py` line 25
```python
PY311 = sys.version_info >= (3, 11)
PY312 = sys.version_info >= (3, 12)
PYPY = platform.python_implementation() == "PyPy"
ISMUSL = "musl" in (sysconfig.get_config_var("HOST_GNU_TYPE") or "")
REF_COUNT = 2 if PY311 else 3

__all__ = [
    "IS64",
```
**Answer line:** `"ISMUSL",`

### Q201 · scientific/client-pandas · `pandas/compat/compressors.py` line 5
```python
"""
Patched ``BZ2File`` and ``LZMAFile`` to handle pickle protocol 5.
"""

```
**Answer line:** `from __future__ import annotations`

### Q202 · scientific/client-pandas · `pandas/compat/compressors.py` line 16
```python

from pandas.compat._constants import PY310

try:
    import bz2

    has_bz2 = True
except ImportError:
```
**Answer line:** `has_bz2 = False`

### Q203 · scientific/client-pandas · `pandas/compat/compressors.py` line 27
```python
    import lzma

    has_lzma = True
except ImportError:
    has_lzma = False


def flatten_buffer(
```
**Answer line:** `b: bytes | bytearray | memoryview | PickleBuffer,`

### Q204 · scientific/client-pandas · `pandas/compat/compressors.py` line 39
```python

    Coerces anything that does not match that description to one that does
    without copying if possible (otherwise will copy).
    """

    if isinstance(b, (bytes, bytearray)):
        return b

```
**Answer line:** `if not isinstance(b, PickleBuffer):`

### Q205 · scientific/client-pandas · `pandas/compat/compressors.py` line 52
```python
        return b.raw()
    except BufferError:
        # perform in-memory copy if buffer is not contiguous
        return memoryview(b).tobytes("A")


if has_bz2:

```
**Answer line:** `class BZ2File(bz2.BZ2File):`

### Q206 · scientific/client-pandas · `pandas/compat/compressors.py` line 70
```python
                return super().write(flatten_buffer(b))


if has_lzma:

    class LZMAFile(lzma.LZMAFile):
        if not PY310:

```
**Answer line:** `def write(self, b) -> int:`

### Q207 · scientific/client-pandas · `pandas/core/_numba/kernels/__init__.py` line 5
```python
from pandas.core._numba.kernels.mean_ import (
    grouped_mean,
    sliding_mean,
)
```
**Answer line:** `from pandas.core._numba.kernels.min_max_ import (`

### Q208 · scientific/client-pandas · `pandas/core/_numba/kernels/__init__.py` line 14
```python
    grouped_min_max,
    sliding_min_max,
)
from pandas.core._numba.kernels.sum_ import (
    grouped_sum,
    sliding_sum,
)
from pandas.core._numba.kernels.var_ import (
```
**Answer line:** `grouped_var,`

### Q209 · scientific/client-pandas · `pandas/core/_numba/kernels/__init__.py` line 23
```python
    sliding_var,
)

__all__ = [
    "sliding_mean",
    "grouped_mean",
    "sliding_sum",
    "grouped_sum",
```
**Answer line:** `"sliding_var",`

### Q210 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 4
```python
"""
Numba 1D mean kernels that can be shared by
* Dataframe / Series
```
**Answer line:** `* groupby`

### Q211 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 16
```python
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np

```
**Answer line:** `from pandas.core._numba.kernels.shared import is_monotonic_increasing`

### Q212 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 26
```python

if TYPE_CHECKING:
    from pandas._typing import npt


@numba.jit(nopython=True, nogil=True, parallel=False)
def add_mean(
    val: float,
```
**Answer line:** `nobs: int,`

### Q213 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 33
```python
    val: float,
    nobs: int,
    sum_x: float,
    neg_ct: int,
    compensation: float,
    num_consecutive_same_value: int,
    prev_value: float,
) -> tuple[int, float, int, float, int, float]:
```
**Answer line:** `if not np.isnan(val):`

### Q214 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 40
```python
) -> tuple[int, float, int, float, int, float]:
    if not np.isnan(val):
        nobs += 1
        y = val - compensation
        t = sum_x + y
        compensation = t - sum_x - y
        sum_x = t
        if val < 0:
```
**Answer line:** `neg_ct += 1`

### Q215 · scientific/client-pandas · `pandas/core/_numba/kernels/mean_.py` line 51
```python
            num_consecutive_same_value += 1
        else:
            num_consecutive_same_value = 1
        prev_value = val

    return nobs, sum_x, neg_ct, compensation, num_consecutive_same_value, prev_value


```
**Answer line:** `@numba.jit(nopython=True, nogil=True, parallel=False)`

### Q216 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 4
```python
from __future__ import annotations

from csv import QUOTE_NONNUMERIC
```
**Answer line:** `from functools import partial`

### Q217 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 11
```python
from csv import QUOTE_NONNUMERIC
from functools import partial
import operator
from shutil import get_terminal_size
from typing import (
    TYPE_CHECKING,
    Literal,
    cast,
```
**Answer line:** `overload,`

### Q218 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 22
```python

import numpy as np

from pandas._config import get_option

from pandas._libs import (
    NaT,
    algos as libalgos,
```
**Answer line:** `lib,`

### Q219 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 31
```python
)
from pandas._libs.arrays import NDArrayBacked
from pandas.compat.numpy import function as nv
from pandas.util._exceptions import find_stack_level
from pandas.util._validators import validate_bool_kwarg

from pandas.core.dtypes.cast import (
    coerce_indexer_dtype,
```
**Answer line:** `find_common_type,`

### Q220 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 39
```python
    find_common_type,
)
from pandas.core.dtypes.common import (
    ensure_int64,
    ensure_platform_int,
    is_any_real_numeric_dtype,
    is_bool_dtype,
    is_dict_like,
```
**Answer line:** `is_hashable,`

### Q221 · scientific/client-pandas · `pandas/core/arrays/categorical.py` line 47
```python
    is_hashable,
    is_integer_dtype,
    is_list_like,
    is_scalar,
    needs_i8_conversion,
    pandas_dtype,
)
from pandas.core.dtypes.dtypes import (
```
**Answer line:** `ArrowDtype,`

### Q222 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 4
```python
"""
Interaction with scipy.sparse matrices.

```
**Answer line:** `Currently only includes to_coo helpers.`

### Q223 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 16
```python
from typing import TYPE_CHECKING

from pandas._libs import lib

from pandas.core.dtypes.missing import notna

from pandas.core.algorithms import factorize
from pandas.core.indexes.api import MultiIndex
```
**Answer line:** `from pandas.core.series import Series`

### Q224 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 26
```python
if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np
    import scipy.sparse

    from pandas._typing import (
        IndexLabel,
```
**Answer line:** `npt,`

### Q225 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 36
```python


def _check_is_partition(parts: Iterable, whole: Iterable):
    whole = set(whole)
    parts = [set(x) for x in parts]
    if set.intersection(*parts) != set():
        raise ValueError("Is not a partition because intersection is not null.")
    if set.union(*parts) != whole:
```
**Answer line:** `raise ValueError("Is not a partition because union is not the whole.")`

### Q226 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 47
```python
def _levels_to_axis(
    ss,
    levels: tuple[int] | list[int],
    valid_ilocs: npt.NDArray[np.intp],
    sort_labels: bool = False,
) -> tuple[npt.NDArray[np.intp], list[IndexLabel]]:
    """
    For a MultiIndexed sparse Series `ss`, return `ax_coords` and `ax_labels`,
```
**Answer line:** `where `ax_coords` are the coordinates along one of the two axes of the`

### Q227 · scientific/client-pandas · `pandas/core/arrays/sparse/scipy_sparse.py` line 55
```python
    where `ax_coords` are the coordinates along one of the two axes of the
    destination sparse matrix, and `ax_labels` are the labels from `ss`' Index
    which correspond to these coordinates.

    Parameters
    ----------
    ss : Series
    levels : tuple/list
```
**Answer line:** `valid_ilocs : numpy.ndarray`

### Q228 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 4
```python
"""Common utilities for Numba operations with groupby ops"""
from __future__ import annotations

```
**Answer line:** `import functools`

### Q229 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 14
```python
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
)

import numpy as np

```
**Answer line:** `from pandas.compat._optional import import_optional_dependency`

### Q230 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 27
```python
)

if TYPE_CHECKING:
    from pandas._typing import Scalar


def validate_udf(func: Callable) -> None:
    """
```
**Answer line:** `Validate user defined function for ops when using Numba with groupby ops.`

### Q231 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 39
```python
    def f(values, index, ...):
        ...

    Parameters
    ----------
    func : function, default False
        user defined function

```
**Answer line:** `Returns`

### Q232 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 48
```python
    -------
    None

    Raises
    ------
    NumbaUtilError
    """
    if not callable(func):
```
**Answer line:** `raise NotImplementedError(`

### Q233 · scientific/client-pandas · `pandas/core/groupby/numba_.py` line 56
```python
        raise NotImplementedError(
            "Numba engine can only be used with a single function."
        )
    udf_signature = list(inspect.signature(func).parameters.keys())
    expected_args = ["values", "index"]
    min_number_args = len(expected_args)
    if (
        len(udf_signature) < min_number_args
```
**Answer line:** `or udf_signature[:min_number_args] != expected_args`

### Q234 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 4
```python
"""
Base and utility classes for tseries type pandas objects.
"""
```
**Answer line:** `from __future__ import annotations`

### Q235 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 13
```python

from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
    Any,
```
**Answer line:** `Callable,`

### Q236 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 24
```python
)
import warnings

import numpy as np

from pandas._config import using_copy_on_write

from pandas._libs import (
```
**Answer line:** `NaT,`

### Q237 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 32
```python
    NaT,
    Timedelta,
    lib,
)
from pandas._libs.tslibs import (
    BaseOffset,
    Resolution,
    Tick,
```
**Answer line:** `parsing,`

### Q238 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 41
```python
    to_offset,
)
from pandas._libs.tslibs.dtypes import freq_to_period_freqstr
from pandas.compat.numpy import function as nv
from pandas.errors import (
    InvalidIndexError,
    NullFrequencyError,
)
```
**Answer line:** `from pandas.util._decorators import (`

### Q239 · scientific/client-pandas · `pandas/core/indexes/datetimelike.py` line 50
```python
    Appender,
    cache_readonly,
    doc,
)
from pandas.util._exceptions import find_stack_level

from pandas.core.dtypes.common import (
    is_integer,
```
**Answer line:** `is_list_like,`

### Q240 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 4
```python
from __future__ import annotations

import datetime as dt
```
**Answer line:** `import operator`

### Q241 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 13
```python
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pytz

from pandas._libs import (
    NaT,
```
**Answer line:** `Period,`

### Q242 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 21
```python
    Period,
    Timestamp,
    index as libindex,
    lib,
)
from pandas._libs.tslibs import (
    Resolution,
    Tick,
```
**Answer line:** `Timedelta,`

### Q243 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 29
```python
    Timedelta,
    periods_per_day,
    timezones,
    to_offset,
)
from pandas._libs.tslibs.offsets import prefix_mapping
from pandas.util._decorators import (
    cache_readonly,
```
**Answer line:** `doc,`

### Q244 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 39
```python
from pandas.util._exceptions import find_stack_level

from pandas.core.dtypes.common import is_scalar
from pandas.core.dtypes.dtypes import DatetimeTZDtype
from pandas.core.dtypes.generic import ABCSeries
from pandas.core.dtypes.missing import is_valid_na_for_dtype

from pandas.core.arrays.datetimes import (
```
**Answer line:** `DatetimeArray,`

### Q245 · scientific/client-pandas · `pandas/core/indexes/datetimes.py` line 48
```python
    tz_to_dtype,
)
import pandas.core.common as com
from pandas.core.indexes.base import (
    Index,
    maybe_extract_name,
)
from pandas.core.indexes.datetimelike import DatetimeTimedeltaMixin
```
**Answer line:** `from pandas.core.indexes.extension import inherit_names`

### Q246 · scientific/client-scikit-learn · `sklearn/__init__.py` line 16
```python
# packages (numpy, scipy, matplotlib).
#
# It aims to provide simple and efficient solutions to learning problems
# that are accessible to everybody and reusable in various contexts:
# machine-learning as a versatile tool for science and engineering.
#
# See https://scikit-learn.org for complete documentation.

```
**Answer line:** `import logging`

### Q247 · scientific/client-scikit-learn · `sklearn/__init__.py` line 53
```python
# On OSX, we can get a runtime error due to multiple OpenMP libraries loaded
# simultaneously. This can happen for instance when calling BLAS inside a
# prange. Setting the following environment variable allows multiple OpenMP
# libraries to be loaded. It should not degrade performances since we manually
# take care of potential over-subcription performance issues, in sections of
# the code where nested OpenMP loops can happen, by dynamically reconfiguring
# the inner OpenMP runtime to temporarily disable it while under the scope of
# the outer OpenMP parallel section.
```
**Answer line:** `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")`

### Q248 · scientific/client-scikit-learn · `sklearn/__init__.py` line 69
```python
    # process. It is used to enable importing subpackages of sklearn when
    # the binaries are not built
    # mypy error: Cannot determine type of '__SKLEARN_SETUP__'
    __SKLEARN_SETUP__  # type: ignore
except NameError:
    __SKLEARN_SETUP__ = False

if __SKLEARN_SETUP__:
```
**Answer line:** `sys.stderr.write("Partial import of sklearn during the build process.\n")`

### Q249 · scientific/client-scikit-learn · `sklearn/__init__.py` line 87
```python
    # it and importing it first would fail if the OpenMP dll cannot be found.
    from . import (
        __check_build,  # noqa: F401
        _distributor_init,  # noqa: F401
    )
    from .base import clone
    from .utils._show_versions import show_versions

```
**Answer line:** `__all__ = [`

### Q250 · scientific/client-scikit-learn · `sklearn/__init__.py` line 94
```python

    __all__ = [
        "calibration",
        "cluster",
        "covariance",
        "cross_decomposition",
        "datasets",
        "decomposition",
```
**Answer line:** `"dummy",`

### Q251 · scientific/client-scikit-learn · `sklearn/__init__.py` line 101
```python
        "decomposition",
        "dummy",
        "ensemble",
        "exceptions",
        "experimental",
        "externals",
        "feature_extraction",
        "feature_selection",
```
**Answer line:** `"gaussian_process",`

### Q252 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 4
```python
"""Helpers to check build environment before actual build of scikit-learn"""

import glob
```
**Answer line:** `import os`

### Q253 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 14
```python
import sys
import tempfile
import textwrap

from setuptools.command.build_ext import customize_compiler, new_compiler


def compile_test_program(code, extra_preargs=None, extra_postargs=None):
```
**Answer line:** `"""Check that some C code can be compiled and run"""`

### Q254 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 25
```python

    start_dir = os.path.abspath(".")

    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            os.chdir(tmp_dir)

            # Write test program
```
**Answer line:** `with open("test_program.c", "w") as f:`

### Q255 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 38
```python
            # Compile, test program
            ccompiler.compile(
                ["test_program.c"], output_dir="objects", extra_postargs=extra_postargs
            )

            # Link test program
            objects = glob.glob(os.path.join("objects", "*" + ccompiler.obj_extension))
            ccompiler.link_executable(
```
**Answer line:** `objects,`

### Q256 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 49
```python
                extra_postargs=extra_postargs,
            )

            if "PYTHON_CROSSENV" not in os.environ:
                # Run test program if not cross compiling
                # will raise a CalledProcessError if return code was non-zero
                output = subprocess.check_output("./test_program")
                output = output.decode(sys.stdout.encoding or "utf-8").splitlines()
```
**Answer line:** `else:`

### Q257 · scientific/client-scikit-learn · `sklearn/_build_utils/pre_build_helpers.py` line 61
```python
        except Exception:
            raise
        finally:
            os.chdir(start_dir)

    return output


```
**Answer line:** `def basic_check_build():`

### Q258 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 4
```python
"""Popular unsupervised clustering algorithms."""

from ._affinity_propagation import AffinityPropagation, affinity_propagation
```
**Answer line:** `from ._agglomerative import (`

### Q259 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 12
```python
from ._agglomerative import (
    AgglomerativeClustering,
    FeatureAgglomeration,
    linkage_tree,
    ward_tree,
)
from ._bicluster import SpectralBiclustering, SpectralCoclustering
from ._birch import Birch
```
**Answer line:** `from ._bisect_k_means import BisectingKMeans`

### Q260 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 19
```python
from ._birch import Birch
from ._bisect_k_means import BisectingKMeans
from ._dbscan import DBSCAN, dbscan
from ._hdbscan.hdbscan import HDBSCAN
from ._kmeans import KMeans, MiniBatchKMeans, k_means, kmeans_plusplus
from ._mean_shift import MeanShift, estimate_bandwidth, get_bin_seeds, mean_shift
from ._optics import (
    OPTICS,
```
**Answer line:** `cluster_optics_dbscan,`

### Q261 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 28
```python
    cluster_optics_xi,
    compute_optics_graph,
)
from ._spectral import SpectralClustering, spectral_clustering

__all__ = [
    "AffinityPropagation",
    "AgglomerativeClustering",
```
**Answer line:** `"Birch",`

### Q262 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 35
```python
    "AgglomerativeClustering",
    "Birch",
    "DBSCAN",
    "OPTICS",
    "cluster_optics_dbscan",
    "cluster_optics_xi",
    "compute_optics_graph",
    "KMeans",
```
**Answer line:** `"BisectingKMeans",`

### Q263 · scientific/client-scikit-learn · `sklearn/cluster/__init__.py` line 42
```python
    "KMeans",
    "BisectingKMeans",
    "FeatureAgglomeration",
    "MeanShift",
    "MiniBatchKMeans",
    "SpectralClustering",
    "affinity_propagation",
    "dbscan",
```
**Answer line:** `"estimate_bandwidth",`

### Q264 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 8
```python
"""Affinity Propagation clustering algorithm."""

# Author: Alexandre Gramfort alexandre.gramfort@inria.fr
#        Gael Varoquaux gael.varoquaux@normalesup.org

# License: BSD 3 clause

```
**Answer line:** `import warnings`

### Q265 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 17
```python
from numbers import Integral, Real

import numpy as np

from .._config import config_context
from ..base import BaseEstimator, ClusterMixin, _fit_context
from ..exceptions import ConvergenceWarning
from ..metrics import euclidean_distances, pairwise_distances_argmin
```
**Answer line:** `from ..utils import check_random_state`

### Q266 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 28
```python


def _equal_similarities_and_preferences(S, preference):
    def all_equal_preferences():
        return np.all(preference == preference.flat[0])

    def all_equal_similarities():
        # Create mask to ignore diagonal of S
```
**Answer line:** `mask = np.ones(S.shape, dtype=bool)`

### Q267 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 41
```python
    return all_equal_preferences() and all_equal_similarities()


def _affinity_propagation(
    S,
    *,
    preference,
    convergence_iter,
```
**Answer line:** `max_iter,`

### Q268 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 49
```python
    max_iter,
    damping,
    verbose,
    return_n_iter,
    random_state,
):
    """Main affinity propagation algorithm."""
    n_samples = S.shape[0]
```
**Answer line:** `if n_samples == 1 or _equal_similarities_and_preferences(S, preference):`

### Q269 · scientific/client-scikit-learn · `sklearn/cluster/_affinity_propagation.py` line 59
```python
        # n_samples clusters, depending on preferences
        warnings.warn(
            "All samples have mutually equal similarities. "
            "Returning arbitrary cluster center(s)."
        )
        if preference.flat[0] > S.flat[n_samples - 1]:
            return (
                (np.arange(n_samples), np.arange(n_samples), 0)
```
**Answer line:** `if return_n_iter`

### Q270 · scientific/client-scikit-learn · `sklearn/compose/__init__.py` line 4
```python
"""Meta-estimators for building composite models with transformers.

In addition to its current contents, this module will eventually be home to
```
**Answer line:** `refurbished versions of :class:`~sklearn.pipeline.Pipeline` and`

### Q271 · scientific/client-scikit-learn · `sklearn/compose/__init__.py` line 15
```python

from ._column_transformer import (
    ColumnTransformer,
    make_column_selector,
    make_column_transformer,
)
from ._target import TransformedTargetRegressor

```
**Answer line:** `__all__ = [`

### Q272 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 5
```python
# Author: Virgile Fritsch <virgile.fritsch@inria.fr>
#
# License: BSD 3 clause

```
**Answer line:** `from numbers import Real`

### Q273 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 16
```python

from ..base import OutlierMixin, _fit_context
from ..metrics import accuracy_score
from ..utils._param_validation import Interval
from ..utils.validation import check_is_fitted
from ._robust_covariance import MinCovDet


```
**Answer line:** `class EllipticEnvelope(OutlierMixin, MinCovDet):`

### Q274 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 26
```python

    Read more in the :ref:`User Guide <outlier_detection>`.

    Parameters
    ----------
    store_precision : bool, default=True
        Specify if the estimated precision is stored.

```
**Answer line:** `assume_centered : bool, default=False`

### Q275 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 33
```python

    assume_centered : bool, default=False
        If True, the support of robust location and covariance estimates
        is computed, and a covariance estimate is recomputed from it,
        without centering the data.
        Useful to work with data whose mean is significantly equal to
        zero but is not exactly zero.
        If False, the robust location and covariance are directly computed
```
**Answer line:** `with the FastMCD algorithm without additional treatment.`

### Q276 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 42
```python

    support_fraction : float, default=None
        The proportion of points to be included in the support of the raw
        MCD estimate. If None, the minimum value of support_fraction will
        be used within the algorithm: `(n_samples + n_features + 1) / 2 * n_samples`.
        Range is (0, 1).

    contamination : float, default=0.1
```
**Answer line:** `The amount of contamination of the data set, i.e. the proportion`

### Q277 · scientific/client-scikit-learn · `sklearn/covariance/_elliptic_envelope.py` line 51
```python
        of outliers in the data set. Range is (0, 0.5].

    random_state : int, RandomState instance or None, default=None
        Determines the pseudo random number generator for shuffling
        the data. Pass an int for reproducible results across multiple function
        calls. See :term:`Glossary <random_state>`.

    Attributes
```
**Answer line:** `----------`

### Q278 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 8
```python
"""
The :mod:`sklearn.pls` module implements Partial Least Squares (PLS).
"""

# Author: Edouard Duchesnay <edouard.duchesnay@cea.fr>
# License: BSD 3 clause

```
**Answer line:** `import warnings`

### Q279 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 17
```python
from abc import ABCMeta, abstractmethod
from numbers import Integral, Real

import numpy as np
from scipy.linalg import svd

from ..base import (
    BaseEstimator,
```
**Answer line:** `ClassNamePrefixFeaturesOutMixin,`

### Q280 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 25
```python
    ClassNamePrefixFeaturesOutMixin,
    MultiOutputMixin,
    RegressorMixin,
    TransformerMixin,
    _fit_context,
)
from ..exceptions import ConvergenceWarning
from ..utils import check_array, check_consistent_length
```
**Answer line:** `from ..utils._param_validation import Interval, StrOptions`

### Q281 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 37
```python

__all__ = ["PLSCanonical", "PLSRegression", "PLSSVD"]


if sp_version >= parse_version("1.7"):
    # Starting in scipy 1.7 pinv2 was deprecated in favor of pinv.
    # pinv now uses the svd to compute the pseudo-inverse.
    from scipy.linalg import pinv as pinv2
```
**Answer line:** `else:`

### Q282 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 52
```python
    # We can not set `cond` or `rcond` for pinv2 in scipy >= 1.3 to keep the
    # same behavior of pinv2 for scipy < 1.3, because the condition used to
    # determine the rank is dependent on the output of svd.
    u, s, vh = svd(a, full_matrices=False, check_finite=False)

    t = u.dtype.char.lower()
    factor = {"f": 1e3, "d": 1e6}
    cond = np.max(s) * factor[t] * np.finfo(t).eps
```
**Answer line:** `rank = np.sum(s > cond)`

### Q283 · scientific/client-scikit-learn · `sklearn/cross_decomposition/_pls.py` line 64
```python
    return np.transpose(np.conjugate(np.dot(u, vh[:rank])))


def _get_first_singular_vectors_power_method(
    X, Y, mode="A", max_iter=500, tol=1e-06, norm_y_weights=False
):
    """Return the first left and right singular vectors of X'Y.

```
**Answer line:** `Provides an alternative to the svd(X'Y) and uses the power method instead.`

### Q284 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 6
```python
"""Dictionary learning."""

# Author: Vlad Niculae, Gael Varoquaux, Alexandre Gramfort
# License: BSD 3 clause

```
**Answer line:** `import itertools`

### Q285 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 14
```python
import itertools
import sys
import time
from numbers import Integral, Real
from warnings import warn

import numpy as np
from joblib import effective_n_jobs
```
**Answer line:** `from scipy import linalg`

### Q286 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 23
```python

from ..base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
    _fit_context,
)
from ..linear_model import Lars, Lasso, LassoLars, orthogonal_mp_gram
```
**Answer line:** `from ..utils import check_array, check_random_state, gen_batches, gen_even_slices`

### Q287 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 32
```python
from ..utils._param_validation import Hidden, Interval, StrOptions, validate_params
from ..utils.extmath import randomized_svd, row_norms, svd_flip
from ..utils.parallel import Parallel, delayed
from ..utils.validation import check_is_fitted


def _check_positive_coding(method, positive):
    if positive and method in ["omp", "lars"]:
```
**Answer line:** `raise ValueError(`

### Q288 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 44
```python

def _sparse_encode_precomputed(
    X,
    dictionary,
    *,
    gram=None,
    cov=None,
    algorithm="lasso_lars",
```
**Answer line:** `regularization=None,`

### Q289 · scientific/client-scikit-learn · `sklearn/decomposition/_dict_learning.py` line 53
```python
    copy_cov=True,
    init=None,
    max_iter=1000,
    verbose=0,
    positive=False,
):
    """Generic sparse coding with precomputed Gram and/or covariance matrices.

```
**Answer line:** `Each row of the result is the solution to a Lasso problem.`

### Q290 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 4
```python
"""
Python implementation of the fast ICA algorithms.

```
**Answer line:** `Reference: Tables 8.3 and 8.4 page 196 in the book:`

### Q291 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 19
```python

import warnings
from numbers import Integral, Real

import numpy as np
from scipy import linalg

from ..base import (
```
**Answer line:** `BaseEstimator,`

### Q292 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 27
```python
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
    _fit_context,
)
from ..exceptions import ConvergenceWarning
from ..utils import as_float_array, check_array, check_random_state
from ..utils._param_validation import Interval, Options, StrOptions, validate_params
```
**Answer line:** `from ..utils.validation import check_is_fitted`

### Q293 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 39
```python

def _gs_decorrelation(w, W, j):
    """
    Orthonormalize w wrt the first j rows of W.

    Parameters
    ----------
    w : ndarray of shape (n,)
```
**Answer line:** `Array to be orthogonalized`

### Q294 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 49
```python
    W : ndarray of shape (p, n)
        Null space definition

    j : int < p
        The no of (from the first) rows of Null space W wrt which w is
        orthogonalized.

    Notes
```
**Answer line:** `-----`

### Q295 · scientific/client-scikit-learn · `sklearn/decomposition/_fastica.py` line 59
```python
    w changed in place
    """
    w -= np.linalg.multi_dot([w, W[:j].T, W[:j]])
    return w


def _sym_decorrelation(W):
    """Symmetric decorrelation
```
**Answer line:** `i.e. W <- (W * W.T) ^{-1/2} * W`

### Q296 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 9
```python
"""Non-negative matrix factorization."""

# Author: Vlad Niculae
#         Lars Buitinck
#         Mathieu Blondel <mathieu@mblondel.org>
#         Tom Dupre la Tour
# License: BSD 3 clause

```
**Answer line:** `import itertools`

### Q297 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 17
```python
import itertools
import time
import warnings
from abc import ABC
from math import sqrt
from numbers import Integral, Real

import numpy as np
```
**Answer line:** `import scipy.sparse as sp`

### Q298 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 25
```python
import scipy.sparse as sp
from scipy import linalg

from .._config import config_context
from ..base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
```
**Answer line:** `_fit_context,`

### Q299 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 33
```python
    _fit_context,
)
from ..exceptions import ConvergenceWarning
from ..utils import check_array, check_random_state, gen_batches, metadata_routing
from ..utils._param_validation import (
    Hidden,
    Interval,
    StrOptions,
```
**Answer line:** `validate_params,`

### Q300 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 43
```python
from ..utils.deprecation import _deprecate_Xt_in_inverse_transform
from ..utils.extmath import randomized_svd, safe_sparse_dot, squared_norm
from ..utils.validation import (
    check_is_fitted,
    check_non_negative,
)
from ._cdnmf_fast import _update_cdnmf_fast

```
**Answer line:** `EPSILON = np.finfo(np.float32).eps`

### Q301 · scientific/client-scikit-learn · `sklearn/decomposition/_nmf.py` line 54
```python
def norm(x):
    """Dot product-based Euclidean norm implementation.

    See: http://fa.bianp.net/blog/2011/computing-the-vector-norm/

    Parameters
    ----------
    x : array-like
```
**Answer line:** `Vector for which to compute the norm.`

### Q302 · scientific/client-scikit-learn · `sklearn/ensemble/_base.py` line 6
```python
"""Base class for ensemble-based estimators."""

# Authors: Gilles Louppe
# License: BSD 3 clause

```
**Answer line:** `from abc import ABCMeta, abstractmethod`

### Q303 · scientific/client-scikit-learn · `sklearn/ensemble/_base.py` line 15
```python
from typing import List

import numpy as np
from joblib import effective_n_jobs

from ..base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier, is_regressor
from ..utils import Bunch, check_random_state
from ..utils._tags import _safe_tags
```
**Answer line:** `from ..utils._user_interface import _print_elapsed_time`

### Q304 · scientific/client-scikit-learn · `sklearn/ensemble/_base.py` line 27
```python

def _fit_single_estimator(
    estimator, X, y, fit_params, message_clsname=None, message=None
):
    """Private function used to fit an estimator within a job."""
    # TODO(SLEP6): remove if condition for unrouted sample_weight when metadata
    # routing can't be disabled.
    if not _routing_enabled() and "sample_weight" in fit_params:
```
**Answer line:** `try:`

### Q305 · scientific/client-scikit-learn · `sklearn/ensemble/_base.py` line 34
```python
    if not _routing_enabled() and "sample_weight" in fit_params:
        try:
            with _print_elapsed_time(message_clsname, message):
                estimator.fit(X, y, sample_weight=fit_params["sample_weight"])
        except TypeError as exc:
            if "unexpected keyword argument 'sample_weight'" in str(exc):
                raise TypeError(
                    "Underlying estimator {} does not support sample weights.".format(
```
**Answer line:** `estimator.__class__.__name__`
