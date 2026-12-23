* Fixed PBT restarts exiting with an argument error by re-running the original training command, including the
  ``train`` subcommand and ``--rl_library rl_games``, and by passing ``--num_envs`` only when it was set.
